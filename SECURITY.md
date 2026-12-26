# Security policy

## Reporting a vulnerability

Report security issues through [GitHub's private vulnerability
reporting](https://github.com/sunildhakad01/PharMatrix/security/advisories/new)
rather than a public issue.

Please include what you did, what happened, and why you believe it is a problem.
A proof of concept helps. You will get an acknowledgement; this is a research
project maintained in spare time, so please do not expect a same-day reply.

## Scope

PharMatrix has a deliberately small attack surface: it is a static site with no
backend, no database, no authentication and no user accounts. Inference runs
entirely in the visitor's browser, and nothing a visitor does is sent anywhere
or persisted server-side.

In scope:

- Anything that would let a page served from this repository execute unintended
  code in a visitor's browser.
- A supply-chain problem in the build or deployment workflows.
- An exported artefact that does not match the model it claims to be — for
  example a decoder whose browser output diverges from the Python model. Export
  refuses to proceed when parity fails, so a way around that check is a real
  finding.
- Credentials or restricted data committed to the repository.

Out of scope:

- The accuracy of a prediction. A wrong or surprising score is a scientific
  issue, not a security one; open an issue instead.
- Denial of service against GitHub Pages.
- Anything requiring a visitor to run attacker-supplied code in their own
  console.

## A note on what this software is

PharMatrix produces computational hypotheses, not medical advice. If you have
found a way to make the interface present a prediction as a verified clinical
interaction assessment, or to suppress its disclaimers, we treat that as a
serious bug and want to hear about it.
