# Security scanning — procedures and reasons

Detail moved out of `AGENTS.md` -> "Scanning & review" so that it loads only
during scanner or Dependabot work. Policy is in `~/.config/agents/AGENTS.md`
-> "Dependencies, advisories, and scanning" and
`~/.claude/instructions/security-scanning.md`.

- SHA-pinned actions get **no Dependabot alerts**: GitHub generates them only
  for actions on semantic versions (docs: "About Dependabot alerts"). So no
  security-update PR can ever fire for a pinned action, an
  `applies-to: security-updates` group over github-actions is dead config, and
  the weekly version update is their only automatic remediation -- which is why
  the github-actions block carries no semver-major ignore. DETECTION comes
  from the `zizmor` job in `security.yml`: it maps each SHA pin to its
  release tag and fails on a known-vulnerable, impostor or unpinned action.
  osv-scanner's `github/actions` plugin only lists the pinned actions: with
  osv-scanner 2.7.0 it did not flag `tj-actions/changed-files`
  (GHSA-mrrh-fwg8-r2c3) at a vulnerable SHA or tag. zizmor looks up a SHA
  pin by one tag: for a root action (owner/repo@sha) the longest tag
  without a `/`, for a sub-action the longest tag under its path or its
  last directory (else the longest of all). The job fails unless that tag, and any tag tied
  with it, is a plain release version (v1, v1.2.3): an untagged commit,
  a non-version tag or a path-prefixed tag matches no advisory. Pin
  released versions.
- Dependabot **alerts** are a per-repo GitHub setting; a config file does not
  turn them on. Without them the config above governs version updates only.
  Check it by HTTP STATUS, not by exit code -- `gh api` exits 0 on success
  and 1 on any failure, and never exits 404 or 403:
  `gh api -i -X GET repos/lelandg/EdgeMesh/vulnerability-alerts`
  204 = on. A 403 is inconclusive until you read the response: a body that
  mentions a rate limit, a `retry-after` header, or
  `x-ratelimit-remaining: 0` means a primary or secondary rate limit (wait,
  then retry); only a 403 with none of those, from a token whose
  `.permissions.admin` (below) is not `true`, means the token lacks admin.
  A 404 means off only when
  `gh api repos/lelandg/EdgeMesh --jq .permissions.admin`
  prints `true`; otherwise the token cannot see the setting. Neither of those
  is the same as off. Enable: same path with `-X PUT`.
- Alerts and automatic security **updates** are two switches, not one. Alerts
  only report; the half that opens PRs is `automated-security-fixes`. Its
  API answers differently: `gh api repos/lelandg/EdgeMesh/automated-security-fixes`
  returns 200 with `{"enabled": ..., "paused": ...}` (updates are on only
  when `enabled` is true and `paused` is false), or 404 when they are
  off. A 404 is also what a token without admin sees, so read it as off
  only when `.permissions.admin` (above) is `true`. Enable with `-X PUT`. It was left OFF while this repo's first-scan advisory backlog was
  open, because enabling it would have opened that backlog as PRs at once.
  PR #6 cleared the backlog, so it is due to be switched on.

Checked 2026-11-25: `gh api repos/lelandg/EdgeMesh/automated-security-fixes`
returned 200 with `{"enabled":false,"paused":false}` from an admin token, so
automatic security updates are still off.

## Scanner exceptions

A passing scan with an exception is not a scan with zero advisories. To see
everything, scan the pinned set with an empty configuration file:

```
osv-scanner scan source --config <empty file> --no-resolve -L requirements.txt:constraints/windows-py312.txt
```

`--no-resolve` is needed here for the reason given in `security.yml`.

### 2026-12-26: Pillow ImageMath (osv-scanner)

| Field | Value |
| --- | --- |
| Advisory | GHSA-rr9w-vmjp-9cg9 (CVE-2026-137940), published 2026-12-22 |
| Affected | pillow, every release through 13.0.0, the latest. No fixed release exists. |
| Impact | Process crash only: `ImageMath` integer `/` or `%` of `INT32_MIN` by `-1`. No confidentiality or integrity impact. |
| Decision | Accepted; approved by the maintainer on 2026-12-26 |
| Expires | 2027-01-21 (`ignoreUntil`); the `osv-scanner` job fails again from that date |
| Where | The trusted configuration written by the `osv-scanner` job in `.github/workflows/security.yml` |

**Not reachable.** The crash needs code that evaluates an integer `ImageMath`
division or modulo on an untrusted mode-`I` image.

- No source file or manifest in this repository mentions `ImageMath`.
- Within Pillow 13.0.0 itself, only `ImageMath.py` refers to the module, so
  opening or converting an image does not reach it.
- No other installed package in the maintainer's EdgeMesh environment refers
  to `ImageMath` (searched 2026-12-26).

**Why it is ignored:** Pillow is a base dependency, so the advisory failed the
`osv-scanner` job on `main` and on every pull request, where it would hide a
new finding.

**Clears when** Pillow publishes a fixed release. Raise `pillow` to the lowest
fixed version in `pyproject.toml` and `constraints/windows-py312.txt`, and
delete the ignore.

**Re-trace before** renewing the exception, or when code or a dependency that
uses `ImageMath` is added.
