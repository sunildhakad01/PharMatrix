import { useMemo, useState } from 'react';

import type { Drug } from '../model/types';

interface DrugPickerProps {
  readonly label: string;
  readonly drugs: readonly Drug[];
  readonly selected: string | null;
  readonly onSelect: (id: string) => void;
  readonly testId: string;
}

export function DrugPicker({
  label,
  drugs,
  selected,
  onSelect,
  testId,
}: DrugPickerProps): JSX.Element {
  const [query, setQuery] = useState('');

  const matches = useMemo(() => {
    const needle = query.trim().toLowerCase();
    if (!needle) return drugs.slice(0, 40);
    return drugs
      .filter((d) => d.name.toLowerCase().includes(needle) || d.id.toLowerCase().includes(needle))
      .slice(0, 40);
  }, [drugs, query]);

  return (
    <div className="picker">
      <label className="picker__label" htmlFor={`${testId}-search`}>
        {label}
      </label>
      <input
        id={`${testId}-search`}
        className="picker__search"
        type="search"
        placeholder="Search by name or DrugBank id"
        value={query}
        onChange={(event) => setQuery(event.target.value)}
        data-testid={`${testId}-search`}
      />
      <select
        className="picker__select"
        size={8}
        value={selected ?? ''}
        onChange={(event) => onSelect(event.target.value)}
        data-testid={testId}
      >
        {matches.map((drug) => (
          <option key={drug.id} value={drug.id}>
            {drug.name}
            {drug.inTrainingSet ? '' : ' (not evaluated)'}
          </option>
        ))}
      </select>
      <p className="picker__count">
        {matches.length} shown of {drugs.length}
      </p>
    </div>
  );
}
