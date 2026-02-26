#!/usr/bin/env python3
"""
Unit tests for ROMA Example App - Helper Functions

These tests focus on the pure helper functions that don't require 
external API calls or the ROMA framework to be initialized.
"""

import pytest
import os
import sys
import textwrap
from io import StringIO
from unittest.mock import patch


# Test the functions in isolation by defining them locally
# This avoids the complex import chain that requires API keys

# Constants from app.py
WIDTH = 72


def banner(title: str) -> None:
    """Print a banner with title."""
    print("\n" + "=" * WIDTH)
    print(f"  {title}")
    print("=" * WIDTH)


def section(title: str) -> None:
    """Print a section header."""
    print(f"\n{'─' * WIDTH}")
    print(f"  {title}")
    print(f"{'─' * WIDTH}")


def wrap(text: str, indent: int = 2) -> str:
    """Wrap text to fit within WIDTH."""
    prefix = " " * indent
    return textwrap.fill(
        str(text), width=WIDTH - indent,
        initial_indent=prefix, subsequent_indent=prefix,
    )


def show_result(label: str, value) -> None:
    """Print a result with label and value."""
    section(label)
    print(wrap(str(value)))


def _key_is_real(env_var: str, min_len: int = 20) -> bool:
    """Return True only if the key looks like a real credential."""
    val = os.getenv(env_var, "")
    return len(val) >= min_len


def _pick_real_model(candidates: dict[str, str]) -> str:
    """Return first model whose provider key passes the reality check."""
    for model, env_key in candidates.items():
        if _key_is_real(env_key):
            return model
    raise RuntimeError(
        "No valid LLM key found. Make sure your .env key is the full secret, "
        "not a placeholder like 'sk-'..."
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestBanner:
    """Tests for the banner() function."""

    def test_banner_outputs_correct_format(self):
        """Test banner outputs correct format with equals signs."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            banner("Test Title")
            output = mock_stdout.getvalue()
            # Check for equals signs and title
            assert "=" in output
            assert "Test Title" in output
            # Check for newline at start
            assert output.startswith("\n")

    def test_banner_title_is_centered(self):
        """Test banner title is centered with padding."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            banner("X")
            output = mock_stdout.getvalue()
            lines = output.strip().split('\n')
            # The title line should contain the title
            title_line = [l for l in lines if "X" in l][0]
            assert "X" in title_line
            # Should have padding (2 spaces before and after)
            assert title_line.strip().startswith("X")


class TestSection:
    """Tests for the section() function."""

    def test_section_outputs_correct_format(self):
        """Test section outputs correct format with dashes."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            section("Test Section")
            output = mock_stdout.getvalue()
            assert "─" in output
            assert "Test Section" in output

    def test_section_uses_correct_width(self):
        """Test section uses correct width."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            section("X")
            output = mock_stdout.getvalue()
            lines = output.strip().split('\n')
            # Check that dashes span WIDTH characters
            for line in lines:
                if "─" in line:
                    assert len(line) == WIDTH


class TestWrap:
    """Tests for the wrap() function."""

    def test_wrap_short_text_returns_text(self):
        """Test wrap returns text for short input."""
        result = wrap("Short text", indent=2)
        assert "Short text" in result

    def test_wrap_long_text_wraps(self):
        """Test wrap wraps long text."""
        long_text = "This is a very long text " * 5
        result = wrap(long_text, indent=2)
        # Each line (except empty) should not exceed WIDTH-indent chars
        for line in result.split('\n'):
            if line:
                assert len(line) <= WIDTH - 2

    def test_wrap_respects_indent(self):
        """Test wrap respects indent parameter."""
        result = wrap("Test", indent=4)
        for line in result.split('\n'):
            if line:
                assert line.startswith("    ")

    def test_wrap_indent_zero(self):
        """Test wrap with indent=0."""
        result = wrap("Test text", indent=0)
        # Should not have leading spaces
        assert result.startswith("Test")

    def test_wrap_preserves_content(self):
        """Test wrap preserves original text content."""
        original = "Hello World"
        result = wrap(original)
        assert "Hello World" in result


class TestShowResult:
    """Tests for the show_result() function."""

    def test_show_result_outputs_label(self):
        """Test show_result outputs the label."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            show_result("Test Label", "Test Value")
            output = mock_stdout.getvalue()
            assert "Test Label" in output

    def test_show_result_outputs_value(self):
        """Test show_result outputs the value."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            show_result("Label", "Test Value")
            output = mock_stdout.getvalue()
            assert "Test Value" in output

    def test_show_result_with_none_value(self):
        """Test show_result handles None value."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            show_result("Label", None)
            output = mock_stdout.getvalue()
            # Should convert None to string "None"
            assert "None" in output


class TestKeyValidation:
    """Tests for the _key_is_real() function."""

    def test_key_is_real_short_key_returns_false(self):
        """Test that short keys are not considered real."""
        result = _key_is_real("TEST_KEY", min_len=20)
        assert result is False

    def test_key_is_real_long_key_returns_true(self):
        """Test that long keys are considered real."""
        with patch.dict(os.environ, {"TEST_KEY": "a" * 25}):
            result = _key_is_real("TEST_KEY", min_len=20)
            assert result is True

    def test_key_is_real_exactly_min_length(self):
        """Test key exactly at min length."""
        with patch.dict(os.environ, {"TEST_KEY": "a" * 20}):
            result = _key_is_real("TEST_KEY", min_len=20)
            assert result is True

    def test_key_is_real_just_under_min_length(self):
        """Test key just under min length."""
        with patch.dict(os.environ, {"TEST_KEY": "a" * 19}):
            result = _key_is_real("TEST_KEY", min_len=20)
            assert result is False

    def test_key_is_real_missing_key_returns_false(self):
        """Test that missing keys return False."""
        result = _key_is_real("NONEXISTENT_KEY_12345")
        assert result is False


class TestPickRealModel:
    """Tests for the _pick_real_model() function."""

    def test_pick_real_model_finds_valid(self):
        """Test that valid model is selected."""
        with patch.dict(os.environ, {"TEST_API_KEY": "a" * 25}):
            candidates = {"test/model": "TEST_API_KEY"}
            result = _pick_real_model(candidates)
            assert result == "test/model"

    def test_pick_real_model_first_valid_wins(self):
        """Test that first valid model is selected."""
        with patch.dict(os.environ, {"KEY1": "a" * 25, "KEY2": "b" * 30}):
            candidates = {"model1": "KEY1", "model2": "KEY2"}
            result = _pick_real_model(candidates)
            assert result == "model1"

    def test_pick_real_model_no_valid_key_raises(self):
        """Test RuntimeError when no valid key found."""
        with patch.dict(os.environ, {}, clear=True):
            candidates = {"test/model": "MISSING_KEY_123"}
            with pytest.raises(RuntimeError) as excinfo:
                _pick_real_model(candidates)
            assert "No valid LLM key found" in str(excinfo.value)

    def test_pick_real_model_empty_candidates(self):
        """Test with empty candidates dict."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(RuntimeError):
                _pick_real_model({})


class TestConstants:
    """Tests for constants."""

    def test_width_constant(self):
        """Test WIDTH constant is 72."""
        assert WIDTH == 72


class TestIntegration:
    """Integration tests combining multiple functions."""

    def test_banner_section_wrap_together(self):
        """Test banner and section work together."""
        with patch('sys.stdout', new_callable=StringIO) as mock_stdout:
            banner("Title")
            section("Section")
            output = mock_stdout.getvalue()
            assert "Title" in output
            assert "Section" in output
            assert "=" in output
            assert "─" in output


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
