<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="logo-light.png">
    <img alt="Zylora" src="logo-dark.png" height="48">
  </picture>
</p>

# zylora

> Serverless GPU functions — deploy ML models with a decorator, scale to zero, pay per GPU-second.

[![PyPI](https://img.shields.io/pypi/v/zylora)](https://pypi.org/project/zylora/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/)

## Quickstart

```bash
pip install zylora
```

Deploy a function with the [`zy` CLI](https://github.com/zylora-dev/zylora-cli/releases) (`pip` installs the SDK only):

```python
# main.py
def handler(text: str) -> dict:
    return {"length": len(text)}
```

```bash
zy init --name length --gpu l4   # writes zylora.toml
zy deploy
```

Call it:

```python
from zylora import Zylora

zy = Zylora()
print(zy.invoke("length", {"text": "hello"}))

zy.batch("length", [{"text": "a"}, {"text": "bb"}])      # many inputs in parallel
job = zy.invoke_async("length", {"text": "hello"})        # queued; job.result() waits
for chunk in zy.stream("generate", {"prompt": "Hi"}):     # for functions that yield
    print(chunk, end="", flush=True)
```

### The `@zylora.fn` decorator

The decorator is a shortcut for **calling** a deployed function by the same name:

```python
import zylora

@zylora.fn(gpu="l4", name="length")
def length(text: str) -> dict:
    return {"length": len(text)}

length("hello")          # runs here, on your machine
length.remote("hello")   # calls the deployed function "length"
```

`zy deploy` does **not** read the decorator. The GPU, timeout, warm instances and entry point come from `zylora.toml`, and libraries come
from `requirements.txt`. Arguments such as `gpu`, `packages`, `concurrency` and `routing` have no effect on the deployment.

## Authentication

Set your API key via environment variable:

```bash
export ZYLORA_API_KEY="zy_live_..."
```

Or use the CLI:

```bash
zy login
```

## Errors

Errors carry the API's `code`. A monthly spend cap that would be exceeded arrives as HTTP 402 with code `spend_cap_reached`
(raised as `InsufficientCreditsError`).

## Documentation

Full documentation: [docs.zylora.dev](https://docs.zylora.dev)

## License

MIT

## Reserved GPUs

Hold GPUs for a day, week or month (Hacker and Team plans, where reservations are enabled).

```python
from zylora import Zylora

zy = Zylora()
r = zy.reservations.create(gpu_type="l4", count=1, term="day", auto_renew=False)  # charges credits
zy.reservations.attach(r.id, "my-function")
zy.reservations.list()
zy.reservations.cancel(r.id)
```

## Published APIs

Call an API that another user published. The call is paid from your credits.

```python
job = zy.listings.call("creator/name", {"url": "https://example.com/a.wav"})
print(job.status, job.output)
```

Publishing is opening in stages; see https://zylora.dev/publish/.
