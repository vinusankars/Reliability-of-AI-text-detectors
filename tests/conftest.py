"""Shared pytest fixtures for the testing suite."""

import pytest
import tempfile
import shutil
import os
from pathlib import Path
from unittest.mock import MagicMock, patch


@pytest.fixture
def temp_dir():
    """Create a temporary directory for testing."""
    temp_dir = tempfile.mkdtemp()
    yield Path(temp_dir)
    shutil.rmtree(temp_dir)


@pytest.fixture
def sample_text():
    """Sample text data for testing."""
    return "This is a sample text for testing purposes."


@pytest.fixture
def sample_texts():
    """Multiple sample texts for testing."""
    return [
        "First sample text for testing.",
        "Second sample text for analysis.",
        "Third text sample for validation."
    ]


@pytest.fixture
def mock_model():
    """Mock transformer model for testing."""
    mock = MagicMock()
    mock.predict.return_value = [0.8, 0.2]  # Sample prediction scores
    return mock


@pytest.fixture
def mock_tokenizer():
    """Mock tokenizer for testing."""
    mock = MagicMock()
    mock.encode.return_value = [101, 102, 103]  # Sample token IDs
    mock.decode.return_value = "decoded text"
    return mock


@pytest.fixture
def sample_data_file(temp_dir):
    """Create a sample data file for testing."""
    file_path = temp_dir / "sample_data.txt"
    with open(file_path, 'w') as f:
        f.write("Sample data line 1\n")
        f.write("Sample data line 2\n")
        f.write("Sample data line 3\n")
    return file_path


@pytest.fixture
def mock_dataset():
    """Mock dataset for testing."""
    mock = MagicMock()
    mock.__len__.return_value = 100
    mock.__getitem__.return_value = {"text": "sample text", "label": 1}
    return mock


@pytest.fixture
def mock_config():
    """Mock configuration object for testing."""
    return {
        "model_name": "test-model",
        "batch_size": 16,
        "learning_rate": 1e-5,
        "max_length": 512,
        "num_epochs": 3
    }


@pytest.fixture
def mock_matplotlib():
    """Mock matplotlib for testing plots without displaying."""
    with patch('matplotlib.pyplot.show'):
        with patch('matplotlib.pyplot.savefig'):
            yield


@pytest.fixture(autouse=True)
def suppress_warnings():
    """Suppress common warnings during testing."""
    import warnings
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=DeprecationWarning)


@pytest.fixture
def mock_nltk():
    """Mock NLTK functions for testing."""
    with patch('nltk.download'):
        with patch('nltk.word_tokenize') as mock_tokenize:
            mock_tokenize.return_value = ['sample', 'tokenized', 'text']
            yield mock_tokenize


@pytest.fixture
def sample_results_dir(temp_dir):
    """Create a sample results directory structure."""
    results_dir = temp_dir / "results"
    results_dir.mkdir()
    (results_dir / "plots").mkdir()
    (results_dir / "data").mkdir()
    return results_dir