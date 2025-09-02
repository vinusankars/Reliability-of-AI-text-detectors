"""Validation tests to ensure testing infrastructure is working correctly."""

import pytest
import sys
import os
from pathlib import Path


def test_pytest_working():
    """Test that pytest is working correctly."""
    assert True


def test_python_version():
    """Test that Python version meets requirements."""
    assert sys.version_info >= (3, 8)


def test_project_structure():
    """Test that the basic project structure exists."""
    project_root = Path(__file__).parent.parent
    
    assert (project_root / "impossibility").exists()
    assert (project_root / "pair-distribution").exists() 
    assert (project_root / "rephrase").exists()
    assert (project_root / "pyproject.toml").exists()


def test_temp_dir_fixture(temp_dir):
    """Test that temp_dir fixture works."""
    assert temp_dir.exists()
    assert temp_dir.is_dir()
    
    test_file = temp_dir / "test.txt"
    test_file.write_text("test content")
    assert test_file.exists()


def test_sample_text_fixture(sample_text):
    """Test that sample_text fixture works."""
    assert isinstance(sample_text, str)
    assert len(sample_text) > 0


def test_sample_texts_fixture(sample_texts):
    """Test that sample_texts fixture works."""
    assert isinstance(sample_texts, list)
    assert len(sample_texts) > 0
    assert all(isinstance(text, str) for text in sample_texts)


def test_mock_model_fixture(mock_model):
    """Test that mock_model fixture works."""
    result = mock_model.predict()
    assert result == [0.8, 0.2]


def test_mock_tokenizer_fixture(mock_tokenizer):
    """Test that mock_tokenizer fixture works."""
    encoded = mock_tokenizer.encode("test")
    decoded = mock_tokenizer.decode([101, 102])
    
    assert encoded == [101, 102, 103]
    assert decoded == "decoded text"


def test_sample_data_file_fixture(sample_data_file):
    """Test that sample_data_file fixture works."""
    assert sample_data_file.exists()
    content = sample_data_file.read_text()
    assert "Sample data line 1" in content


def test_mock_config_fixture(mock_config):
    """Test that mock_config fixture works."""
    assert "model_name" in mock_config
    assert mock_config["batch_size"] == 16


@pytest.mark.unit
def test_unit_marker():
    """Test that unit marker works."""
    assert True


@pytest.mark.integration  
def test_integration_marker():
    """Test that integration marker works."""
    assert True


@pytest.mark.slow
def test_slow_marker():
    """Test that slow marker works."""
    assert True


class TestClassExample:
    """Example test class to validate class-based testing."""
    
    def test_class_method(self):
        """Test method within a test class."""
        assert 1 + 1 == 2