# AutoSim Plugin for Codex

AutoSim discovers executable Python or Julia models from scientific trajectory (`rollout`) or paired input-output (`predict`) data. This plugin bundles the four AutoSim skills for Codex Desktop and Codex CLI:

- `autosim-quickstart`: check a local AutoSim installation and run built-in examples (`damped-wave`, `driven-oscillator`, `plankton-patches`, `turbulent-radiative-layer-2d`).
- `autosim-prepare-data`: verify problem fit (`rollout` or `predict`), package data with leakage-free train/validation/test splits, and scaffold an application directory.
- `autosim-search`: run discovery searches with interactive pre-launch approval summaries, inspect held-out test metrics, and open the results viewer.
- `autosim-find-literature`: search for reference papers, parameter ranges, canonical models, and public datasets relevant to a physical system.

## Install

Install from the AutoSim GitHub marketplace in Codex CLI or Codex Desktop:

```sh
codex plugin marketplace add SakanaAI/AutoSim --ref main
codex plugin add autosim@sakana-autosim
```

The plugin bundles the skills only. Install the local `autosim` CLI (`@sakana-ai/autosim`) and Python evaluator environment following the [AutoSim installation guide](https://github.com/SakanaAI/AutoSim#install).

## Links

- [Interactive blog](https://pub.sakana.ai/autosim/)
- [Source repository](https://github.com/SakanaAI/AutoSim)
- [Preprint (arXiv:2612.11280)](https://arxiv.org/abs/2612.11280)
- [Issues and support](https://github.com/SakanaAI/AutoSim/issues)

## License

Apache License 2.0 (see [LICENSE](LICENSE)).
