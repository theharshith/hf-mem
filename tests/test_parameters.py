"""Integration tests for --parameters flag (requires network access to HF Hub)."""
import asyncio
import json
import os
import subprocess
import sys

import pytest

from hf_mem import aparam_count, arun, param_count

# Use the installed entry-point so that CLI routing goes through main().
_HF_MEM_BIN = os.path.join(os.path.dirname(sys.executable), "hf-mem")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_cli(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [_HF_MEM_BIN, *args],
        capture_output=True,
        text=True,
    )


# ---------------------------------------------------------------------------
# Python API tests
# ---------------------------------------------------------------------------

class TestParamCountProperty:
    def test_safetensors_gpt2(self):
        result = asyncio.run(arun(model_id="openai-community/gpt2"))
        assert isinstance(result.param_count, int)
        assert result.param_count == 137_022_720

    def test_safetensors_qwen2_half_b(self):
        result = asyncio.run(arun(model_id="Qwen/Qwen2-0.5B"))
        assert isinstance(result.param_count, int)
        assert result.param_count > 0

    def test_param_count_sync(self):
        assert param_count("openai-community/gpt2") == 137_022_720

    def test_aparam_count_async(self):
        assert asyncio.run(aparam_count("openai-community/gpt2")) == 137_022_720

    def test_to_params_json_gpt2(self):
        result = asyncio.run(arun(model_id="openai-community/gpt2"))
        j = result.to_params_json()
        assert j["model_id"] == "openai-community/gpt2"
        assert j["param_count"] == 137_022_720
        # Should not contain memory / kv_cache keys
        assert "memory" not in j
        assert "kv_cache" not in j


# ---------------------------------------------------------------------------
# CLI tests — human-readable output
# ---------------------------------------------------------------------------

class TestParametersCLIHuman:
    def test_gpt2_contains_param_count(self):
        proc = _run_cli("--model-id", "openai-community/gpt2", "--parameters")
        assert proc.returncode == 0, proc.stderr
        # Should contain something like "124.44M"
        assert "M" in proc.stdout or "B" in proc.stdout

    def test_gpt2_output_has_raw_count(self):
        proc = _run_cli("--model-id", "openai-community/gpt2", "--parameters")
        assert proc.returncode == 0, proc.stderr
        # Raw integer should appear with comma formatting
        assert "137,022,720" in proc.stdout


# ---------------------------------------------------------------------------
# CLI tests — JSON output
# ---------------------------------------------------------------------------

class TestParametersCLIJson:
    def test_gpt2_json_structure(self):
        proc = _run_cli(
            "--model-id", "openai-community/gpt2",
            "--parameters", "--json-output",
        )
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout)
        assert data["model_id"] == "openai-community/gpt2"
        assert data["param_count"] == 137_022_720
        assert "memory" not in data

    def test_qwen2_json_positive_count(self):
        proc = _run_cli(
            "--model-id", "Qwen/Qwen2-0.5B",
            "--parameters", "--json-output",
        )
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout)
        assert data["param_count"] > 0

    def test_json_output_alone_still_works(self):
        """--json-output without --parameters should still return memory info."""
        proc = _run_cli("--model-id", "openai-community/gpt2", "--json-output")
        assert proc.returncode == 0, proc.stderr
        data = json.loads(proc.stdout)
        assert "memory" in data
        assert "param_count" not in data  # param_count not in top-level memory-only JSON
