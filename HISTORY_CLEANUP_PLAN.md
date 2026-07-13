# History cleanup plan

This document is a review plan only. No history rewrite, force-push, remote update, or GitHub visibility change has been performed.

## Sensitive paths found in history

| Path | Content category | Refs containing history |
|---|---|---|
| `data_raw/` | original mixed medical workbooks | `refs/heads/master`, `refs/heads/portfolio-hardening` |
| `data_parquet/` | prepared row-level medical datasets | `refs/heads/master`, `refs/heads/portfolio-hardening` |
| `users_db.json` | local user profile and analysis-history storage | `refs/heads/master`, `refs/heads/portfolio-hardening` |
| `history_export.csv` | exported analysis history | `refs/heads/master`, `refs/heads/portfolio-hardening` |
| `reports/*.docx` | reports with personal author metadata and potentially embedded row-level material | `refs/heads/master`, `refs/heads/portfolio-hardening` |
| `reports/*_columns.csv` | schema audits derived from private medical tables | `refs/heads/master`, `refs/heads/portfolio-hardening` |
| `artifacts/*/schema.json` | historical private-source schema metadata | `refs/heads/master`, `refs/heads/portfolio-hardening` |

No tags were present during the review. Before an approved cleanup, repeat the scan for all local and remote refs, pull-request refs, releases, forks, and mirrors.

## Preconditions

1. Restrict access and stop normal pushes during the cleanup window.
2. Keep an encrypted, access-controlled backup outside the repository.
3. Confirm the exact paths and data-owner/privacy response with the responsible people.
4. Rotate any credentials if a separate all-history secret scan finds them.
5. Coordinate with every collaborator who has an old clone.
6. Obtain explicit approval for rewriting history and force-pushing rewritten refs.

## Example procedure after approval

Use a fresh mirror clone in a new directory; do not run the cleanup in the working copy used for development.

```powershell
git clone --mirror <repository-url> immunorisk-studio-cleanup.git
cd immunorisk-studio-cleanup.git

git filter-repo --sensitive-data-removal --invert-paths `
  --path data_raw `
  --path data_parquet `
  --path users_db.json `
  --path history_export.csv `
  --path-glob 'reports/*.docx' `
  --path-glob 'reports/*_columns.csv' `
  --path-glob 'artifacts/*/schema.json'
```

The command is an example, not an instruction to execute automatically. Re-check renamed or alternative paths before running it.

## Verification before any remote update

```powershell
git log --all -- data_raw data_parquet users_db.json history_export.csv reports artifacts
git rev-list --objects --all
git fsck --full
```

Additionally:

- scan every rewritten ref with a secret scanner;
- verify that no direct identifiers or row-level medical files remain;
- compare the expected branch/tag set with the mirror;
- review `git filter-repo` changed refs and first changed commits;
- confirm that protected backup files are readable and hash-verified.

## Remote cleanup after separate approval

An approved history rewrite requires a coordinated force-push of the mirror, cleanup of pull-request/cached references with GitHub Support, and remediation of forks or other clones. A normal deletion commit is not sufficient.

After the remote rewrite, collaborators must discard affected clones and create fresh clones. Merging an old branch can reintroduce the removed objects.
