import { useCallback, useEffect, useMemo, useRef, useState } from 'react';

import { Disclaimer } from './components/Disclaimer';
import { DrugPicker } from './components/DrugPicker';
import { PredictionCard } from './components/PredictionCard';
import { ScoreBar } from './components/ScoreBar';
import type { Artifacts } from './model/artifacts';
import { loadArtifacts } from './model/artifacts';
import { InferenceEngine } from './model/engine';
import type { EvidenceTable } from './model/evidence';
import { loadEvidence } from './model/evidence';
import type { Drug, Prediction } from './model/types';

const MODEL_BASE = `${import.meta.env.BASE_URL}model/`;

export function App(): JSX.Element {
  const [artifacts, setArtifacts] = useState<Artifacts | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [left, setLeft] = useState<string | null>(null);
  const [right, setRight] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [ranked, setRanked] = useState<readonly Prediction[] | null>(null);
  const [busy, setBusy] = useState(false);
  const engineRef = useRef<InferenceEngine | null>(null);
  const [evidence, setEvidence] = useState<EvidenceTable | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    loadArtifacts(MODEL_BASE, controller.signal)
      .then((loaded) => {
        setArtifacts(loaded);
        const worker = new Worker(new URL('./workers/inference.worker.ts', import.meta.url), {
          type: 'module',
        });
        engineRef.current = new InferenceEngine(worker, loaded, `${MODEL_BASE}decoder.onnx`);
        // Evidence is supplementary: a failure here must not stop scoring, so
        // it is loaded separately and its error is swallowed rather than
        // surfaced as a model fault.
        loadEvidence(MODEL_BASE, loaded.drugs.order, controller.signal)
          .then(setEvidence)
          .catch(() => setEvidence(null));
      })
      .catch((cause: unknown) => {
        if (controller.signal.aborted) return;
        setError(cause instanceof Error ? cause.message : String(cause));
      });
    return () => {
      controller.abort();
      engineRef.current?.dispose();
      engineRef.current = null;
    };
  }, []);

  const drugs = useMemo<readonly Drug[]>(() => {
    if (!artifacts) return [];
    const trained = new Set(artifacts.evaluation.drugs_in_training_set);
    return artifacts.drugs.order
      .map((id) => ({
        id,
        name: artifacts.drugs.names[id] ?? id,
        inTrainingSet: trained.has(id),
      }))
      .sort((a, b) => a.name.localeCompare(b.name));
  }, [artifacts]);

  const predict = useCallback(async () => {
    const engine = engineRef.current;
    if (!engine || !left || !right) return;
    setBusy(true);
    setError(null);
    try {
      setPrediction(await engine.scorePair(left, right));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setBusy(false);
    }
  }, [left, right]);

  const rank = useCallback(async () => {
    const engine = engineRef.current;
    if (!engine || !left) return;
    setBusy(true);
    setError(null);
    try {
      setRanked(await engine.rankAgainstAll(left, 25));
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setBusy(false);
    }
  }, [left]);

  return (
    <main className="app">
      <header className="app__header">
        <h1>PharMatrix</h1>
        <p className="app__tagline">Connecting molecules. Uncovering interactions.</p>
      </header>

      <Disclaimer />

      {error ? (
        <p className="app__error" role="alert" data-testid="error">
          {error}
        </p>
      ) : null}

      {!artifacts ? (
        <p data-testid="loading">Loading the model…</p>
      ) : (
        <>
          <section className="app__status" data-testid="model-status">
            <h2>Model</h2>
            <p>
              {artifacts.manifest.num_drugs.toLocaleString()} drugs,{' '}
              {artifacts.manifest.embedding_dim}-dimensional embeddings,{' '}
              {artifacts.manifest.decoder_parameters.toLocaleString()}-parameter decoder running in
              your browser. Python and browser agree to{' '}
              {artifacts.manifest.max_absolute_difference.toExponential(2)}.
            </p>
            <p>
              Held-out AUROC {artifacts.evaluation.test_auroc.toFixed(4)} on the{' '}
              {artifacts.evaluation.protocol.replace('_', ' ')} split with degree-aware negatives.
              Only {artifacts.evaluation.drugs_in_training_set.length} of{' '}
              {artifacts.manifest.num_drugs} drugs were in the training label set.
            </p>
          </section>

          <section className="app__pickers">
            <DrugPicker
              label="First drug"
              drugs={drugs}
              selected={left}
              onSelect={setLeft}
              testId="left-drug"
            />
            <DrugPicker
              label="Second drug"
              drugs={drugs}
              selected={right}
              onSelect={setRight}
              testId="right-drug"
            />
          </section>

          <div className="app__actions">
            <button type="button" onClick={predict} disabled={!left || !right || busy} data-testid="predict">
              Score this pair
            </button>
            <button type="button" onClick={rank} disabled={!left || busy} data-testid="rank">
              Rank all drugs against the first
            </button>
          </div>

          {prediction ? (
            <PredictionCard
              prediction={prediction}
              evaluation={artifacts.evaluation}
              shared={evidence?.shared(prediction.left.id, prediction.right.id) ?? null}
              correlation={evidence?.spearmanVsModel ?? null}
            />
          ) : null}

          {ranked ? (
            <section className="app__ranked" data-testid="ranked">
              <h2>Highest scoring candidates</h2>
              <p className="app__ranked-note">
                Scored at request time against all {artifacts.manifest.num_drugs - 1} other drugs.
                A high score is a hypothesis to investigate, not a finding.
              </p>
              <ol className="ranked-list">
                {ranked.map((item) => (
                  <li key={item.right.id} className="ranked-list__item">
                    <span className="ranked-list__name">
                      {item.right.name}
                      {item.outsideEvaluatedPopulation ? ' (not evaluated)' : ''}
                    </span>
                    <ScoreBar score={item.score} />
                  </li>
                ))}
              </ol>
            </section>
          ) : null}
        </>
      )}

      <footer className="app__footer">
        <p>
          Source code MIT. Data from Hetionet (CC BY-NC 4.0 and CC BY-NC-SA 4.0 in part) and
          DrugCentral (CC BY 4.0). No DrugBank-derived data is redistributed here.
        </p>
      </footer>
    </main>
  );
}
