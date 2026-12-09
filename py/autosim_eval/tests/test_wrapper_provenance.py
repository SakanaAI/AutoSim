"""Static safety contracts for the agent adapter shipped in `adapters/` (its behaviour is tested
against a fake and the real headless CLI in `src/agents/adapters.test.ts`)."""

import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
ADAPTERS = ROOT / "adapters"


def adapter() -> str:
    return (ADAPTERS / "headless.sh").read_text()


def test_the_headless_adapter_is_the_only_adapter():
    assert sorted(p.name for p in ADAPTERS.iterdir()) == ["headless.sh"]


def test_the_adapter_never_sources_or_reads_a_credential_file():
    """Credentials reach a call only from the parent's environment, where the framework inventories
    and redacts them; an adapter that read a key file would bypass that inventory."""
    for line in adapter().splitlines():
        stripped = line.strip()
        if stripped.startswith("#"):
            continue
        assert not re.match(r"^\.\s+\S", stripped), f"sources {stripped}"
        assert "auth.json" not in stripped and "credentials" not in stripped.lower(), stripped


def test_the_adapter_always_passes_an_explicit_model():
    """The headless CLI falls back to a built-in model when none is passed; the adapter refuses to
    start without one and passes it on every attempt."""
    text = adapter()
    assert '[ -n "$AD_MODEL" ] || ad_fail' in text
    assert '--debug --usage --model "$AD_MODEL"' in text


def test_retry_numbered_attempt_files_with_bounded_outcome_manifests():
    text = adapter()
    assert 'attempt_stem="$AD_STEM.retry-$(printf' in text
    for suffix in ("prompt.md", "log", "argv", "meta.json", "final.md", "usage.json", "rollout.jsonl"):
        assert f'"$attempt_stem.{suffix}"' in text, suffix
    for field in ("durationSeconds", "timeoutSeconds", "timedOut", "stalled", "exitCode", "outcome"):
        assert field in text, field
    for field in ("attemptId", "retry", "resumeRequested", "resumed", "accountNamespace", "providerBinary"):
        assert field in text, field


def test_the_prompt_travels_in_a_file_and_never_as_an_argument():
    """Linux caps one exec argument at 131072 bytes; an assembled prompt crosses that after a few
    admitted simulations."""
    text = adapter()
    launch = text.split("launch_attempt() {", 1)[1].split("\n}\n", 1)[0]
    assert '--prompt-file "$attempt_stem.prompt.md"' in launch
    assert "$PROMPT" not in launch and "$_eff" not in launch


def test_the_adapter_names_no_internal_paths_models_or_profiles():
    text = adapter()
    for word in ("/home/", "/Users/", "--profile"):
        assert word not in text, word
