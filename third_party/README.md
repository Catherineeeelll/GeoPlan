# Third-party source

`third_party/llava-rad/` is intentionally absent from the public distribution.
The run scripts default to `${ASSET_ROOT}/third_party/llava-rad`; a repository-
local clone is also supported through `GEOPLAN_LLAVA_SOURCE_ROOT`.
Fetch the exact upstream source snapshot before running the server preflight:

```bash
git clone https://github.com/microsoft/LLaVA-Rad.git third_party/llava-rad
git -C third_party/llava-rad checkout 1fc44096cc5766c28d8a3329240c8423100ce3df
```

Do not commit or redistribute that directory. LLaVA-Rad is governed by its
upstream Microsoft Research License, not GeoPlan-MLLM's MIT license. The
preflight checks the registered revision when Git metadata is available and
always verifies the required Python module layout.
