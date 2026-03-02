# Changelog

## [0.4.0](https://github.com/flowmeter-nxt/upso-flow-analyzer/compare/v0.3.0...v0.4.0) (2026-02-04)

### Features

- add dagster_home ([#237](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/237)) ([f99b665](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/f99b665389d82fb96d469983b79a8ec3871ecfd3))
- add logging decorator ([#227](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/227)) ([9816422](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/98164224d282e2e5a4c2596d509f9d951fe6d404))
- **azure-delta-writer:** implemented azure delta writer ([#226](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/226)) ([de01b9b](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/de01b9b1a986bf8d8bcf402d37b74f5c1e9b9dc8))
- emlichheim dagster sensor ([#216](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/216)) ([2aa21bf](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/2aa21bf7d44c536caecba564faf615f46dcb7810))
- **emlichheim-sandbox:** Added notebook for easy data acces for em ([#224](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/224)) ([89cbf31](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/89cbf313817b554e491d821d3e44727dac0492c2))
- gram schmidt preprocessing ([#223](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/223)) ([657570d](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/657570d54968e6c3769529c883d9c153e1d52924))
- onnx_converter ([#128](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/128)) ([0c47f66](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/0c47f66c4cdd4cfb18388ae0df62f27bc83484be))
- optimize dagster sensors ([#240](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/240)) ([95372af](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/95372afb3bddd54cff1aa5021a291bd10742176a))
- prevent outliers and segment reference data ([#238](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/238)) ([f4a6b9f](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/f4a6b9f73134ff9ed4067aba59d07aedfbdb1cc0))
- **task-runner:** Added poethepoet as pythonic taskrunner for the project ([#239](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/239)) ([933b110](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/933b110764eb51625c1f44785c2760120dd2606c))

### Bug Fixes

- add logs to inference sensors ([#218](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/218)) ([4f8a42c](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/4f8a42cb8ee4d6ff58c106008560d205a41d4997))
- datahandler with config ([#229](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/229)) ([91058ee](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/91058ee539523e56bfdfc9a96f4e778c95afa2a3))
- datahandler with loaded config ([#228](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/228)) ([fea4c63](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/fea4c635284cd958e5a18cee61076fdb34f3bdbf))
- dependabot: update ecosystems ([#232](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/232)) ([0822a16](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/0822a16fde9a75c4e3337e547f87a9f78a86581d))
- prevent division by zero. Read flow_phases for gaussianprocess ([#244](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/244)) ([41a3769](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/41a376966423dd1ae84dc59157664475b5f8b179))
- reference resource group in tf ([#219](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/219)) ([72526ab](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/72526abd8fb9014776e0efd252ff4ddaa311333b))
- removed common number of bscans for stability ([#243](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/243)) ([5fc5146](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/5fc51461fb4302d35269b86a366b8b4fe4944121))
- repair data handler emulation job ([#225](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/225)) ([53d9eeb](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/53d9eebc23742ff43156a80d609d96b9f25c6301))

## [0.3.0](https://github.com/flowmeter-nxt/upso-flow-analyzer/compare/v0.2.0...v0.3.0) (2026-01-12)

### Features

- use v1 of gitgh ([#210](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/210)) ([8f7dfc1](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/8f7dfc144eb9226189c48cb2c2d9a39567d97229))

### Bug Fixes

- do not include components in tag ([#208](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/208)) ([1804622](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/1804622f1ec4fbefe43d2263c2314a3e72ba2a03))

## [0.2.0](https://github.com/flowmeter-nxt/upso-flow-analyzer/compare/flowanalyzer-v0.1.0...flowanalyzer-v0.2.0) (2026-01-12)

### Features

- emlichheim pipeline ([#193](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/193)) ([7e46aed](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/7e46aeda1546995e426647715029f1f510eb33fb))
- new deployment workflow using release please ([1042987](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/1042987ae983003f86fe854eaeccc78337a79563))
- new deployment workflow using release please ([7568991](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/756899141eb1e098242a20607fe73ad40470a5e3))
- use image workflow from action ([#204](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/204)) ([9212f37](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/9212f377d5ddcdd40aba3821649b7d4501d888ef))
- use temperature in autocalibration ([#174](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/174)) ([892089c](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/892089c47a6f8490c1ec32b98ff3257d035b60ef))

### Bug Fixes

- acr login ([b0c47e9](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/b0c47e90241220681eb799ae221ce2f242b6ddf4))
- acr login ([44d5b32](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/44d5b32819f1754adf13a60d0bc91dba828aa7ee))
- Allow deltalake as container name for azure. ([#195](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/195)) ([e8e876a](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/e8e876a02c380f262508ae0ad098d98484887193))
- auth for terraform storage ([7e6db9e](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/7e6db9efcc76aea496f4c04b7df9c42d22758da7))
- auth for terraform storage ([8fabb7a](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/8fabb7a25708972dfed967f7472a2826f6793639))
- docker build secrets ([2c12f29](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/2c12f29f7d4786701d593f0b30712c6470309bbf))
- domain of prod storage ([63531c7](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/63531c7f3f23f57d22543664ce446916cfe9c9a5))
- process all files in the emlichheim inference. ([#196](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/196)) ([d311773](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/d311773f6e81df64de1feb09cbcdd3ebcab15a37))
- prod storage domain ([9713621](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/9713621a043f9bbc493702c617087a1264df4272))
- reference of action ([#206](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/206)) ([8c594f4](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/8c594f4e60cabcfca47231c2a3984993a089a6f5))
- remove no name folder creation 2 ([#192](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/192)) ([83e8832](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/83e8832529b3c7bdbd5f739b066956967c2cb45a))
- remove unnecessary acr login ([#203](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/203)) ([72850ec](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/72850ecb58684a5167edabaa04818e5da112b342))
- run image build in correct environment ([#207](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/207)) ([26bbf52](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/26bbf52c1e3270a7b604d0dead22cb7a13e1f785))
- **storage:** job history saving and blob listing ([746e868](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/746e8683ab994450245ec42186b97349b37a3db6))
- use correct gaia workload identity module ([9ff771b](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/9ff771b20cfc85c9a8d82930619ae05122f901d9))
- use docker build secrets ([993c7e2](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/993c7e23333066a323eeb17fb9ff44d9640b5fdf))
- workflow syntax ([#205](https://github.com/flowmeter-nxt/upso-flow-analyzer/issues/205)) ([efe586b](https://github.com/flowmeter-nxt/upso-flow-analyzer/commit/efe586b6bc2fd077a001464286b3a81616cf7bd8))
