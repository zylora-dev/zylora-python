# Changelog

## 0.4.1 (2027-01-02)

- New GPU types: `a40`, `rtx_a6000` and `rtx_pro_6000`.

## 0.4.0 (2027-01-01)

- New: `zy.listings` to find and call published APIs (`search`, `call`, `start`, `job`, and async forms). Publishing is opening in stages; until your account is invited these answer "not found".

## 0.3.1 (unreleased)

- `stream()` now yields the function's output. Before, it yielded nothing.
- `stream()` raises when the run fails.

## 0.3.0 (2026-12-16)

- Reserve GPUs with `zy.reservations`: list, create, update, cancel, attach and detach. Buying calls are never retried.

## 0.2.1 (2026-12-16)

- `job.result()` waits up to 15 minutes by default, so a queued run or a slow cold start is not cut off.

## 0.2.0 (2026-12-16)

- Errors carry the API's stable codes and hints.

## 0.1.1 (2026-12-15)

- Maintenance release.

## 0.1.0 (2026-04-15)

- First release.
