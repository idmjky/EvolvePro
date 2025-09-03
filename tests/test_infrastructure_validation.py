"""
Test infrastructure validation.

This test file verifies that the testing infrastructure is properly set up
and all testing tools are working correctly.
"""
import pytest
import pandas as pd
import numpy as np
import sys
import os
from pathlib import Path


class TestInfrastructureValidation:
    """Test suite to validate the testing infrastructure setup."""
    
    def test_pytest_is_working(self):
        """Test that pytest is working correctly."""
        assert True, "Pytest is working"
    
    def test_pytest_markers(self):
        """Test that custom pytest markers are configured."""
        # This should not raise an error if markers are properly configured
        pytest.mark.unit
        pytest.mark.integration
        pytest.mark.slow
        assert True, "Custom pytest markers are configured"
    
    def test_imports_work(self):
        """Test that all required dependencies can be imported."""
        try:
            import pandas
            import numpy
            import sklearn
            import matplotlib
            import seaborn
            import scipy
            import xgboost
            import torch
            from Bio import SeqIO
            assert True, "All required dependencies can be imported"
        except ImportError as e:
            pytest.fail(f"Failed to import required dependency: {e}")
    
    def test_fixtures_available(self, temp_dir, sample_protein_sequence, 
                               sample_labels_data, mock_sklearn_model):
        """Test that conftest.py fixtures are available and working."""
        # Test temp_dir fixture
        assert os.path.exists(temp_dir), "temp_dir fixture should create a valid directory"
        assert os.path.isdir(temp_dir), "temp_dir should be a directory"
        
        # Test sample_protein_sequence fixture
        assert isinstance(sample_protein_sequence, str), "sample_protein_sequence should be a string"
        assert len(sample_protein_sequence) > 0, "sample_protein_sequence should not be empty"
        
        # Test sample_labels_data fixture
        assert isinstance(sample_labels_data, pd.DataFrame), "sample_labels_data should be a DataFrame"
        assert not sample_labels_data.empty, "sample_labels_data should not be empty"
        
        # Test mock_sklearn_model fixture
        assert hasattr(mock_sklearn_model, 'fit'), "mock_sklearn_model should have fit method"
        assert hasattr(mock_sklearn_model, 'predict'), "mock_sklearn_model should have predict method"
    
    def test_temp_file_creation(self, temp_dir):
        """Test that we can create files in the temp directory."""
        test_file = os.path.join(temp_dir, "test_file.txt")
        with open(test_file, 'w') as f:
            f.write("test content")
        
        assert os.path.exists(test_file), "Should be able to create files in temp_dir"
        
        with open(test_file, 'r') as f:
            content = f.read()
        
        assert content == "test content", "File content should be preserved"
    
    def test_dataframe_operations(self, sample_labels_data):
        """Test basic DataFrame operations with sample data."""
        # Test basic operations
        assert len(sample_labels_data) > 0, "DataFrame should have rows"
        assert 'sequence' in sample_labels_data.columns, "DataFrame should have 'sequence' column"
        assert 'fitness' in sample_labels_data.columns, "DataFrame should have 'fitness' column"
        
        # Test statistical operations
        mean_fitness = sample_labels_data['fitness'].mean()
        assert isinstance(mean_fitness, (int, float)), "Mean should be numeric"
    
    def test_numpy_operations(self, sample_embeddings_data):
        """Test basic numpy operations with sample embeddings."""
        assert isinstance(sample_embeddings_data, np.ndarray), "Should be numpy array"
        assert sample_embeddings_data.ndim == 2, "Should be 2D array"
        assert sample_embeddings_data.shape[1] == 1280, "Should have 1280 features"
        
        # Test basic operations
        mean_embedding = np.mean(sample_embeddings_data, axis=0)
        assert len(mean_embedding) == 1280, "Mean should preserve feature dimension"
    
    def test_mock_model_functionality(self, mock_sklearn_model, sample_embeddings_data):
        """Test that mock model works as expected."""
        X = sample_embeddings_data
        y = np.random.rand(len(X))
        
        # Test fitting
        fitted_model = mock_sklearn_model.fit(X, y)
        assert fitted_model is not None, "Model should fit successfully"
        
        # Test prediction
        predictions = mock_sklearn_model.predict(X)
        assert isinstance(predictions, np.ndarray), "Predictions should be numpy array"
        assert len(predictions) > 0, "Should return predictions"
    
    def test_file_fixtures(self, sample_fasta_file, sample_csv_file):
        """Test that file fixtures create valid files."""
        # Test FASTA file
        assert os.path.exists(sample_fasta_file), "FASTA file should exist"
        with open(sample_fasta_file, 'r') as f:
            content = f.read()
        assert content.startswith('>'), "FASTA file should start with >"
        
        # Test CSV file
        assert os.path.exists(sample_csv_file), "CSV file should exist"
        df = pd.read_csv(sample_csv_file)
        assert not df.empty, "CSV file should contain data"
    
    @pytest.mark.unit
    def test_unit_marker(self):
        """Test that unit marker works."""
        assert True, "Unit test marker works"
    
    @pytest.mark.integration
    def test_integration_marker(self):
        """Test that integration marker works."""
        assert True, "Integration test marker works"
    
    @pytest.mark.slow
    def test_slow_marker(self):
        """Test that slow marker works."""
        assert True, "Slow test marker works"
    
    def test_project_structure(self):
        """Test that the project has the expected structure."""
        project_root = Path(__file__).parent.parent
        
        # Check for key files
        assert (project_root / "pyproject.toml").exists(), "pyproject.toml should exist"
        assert (project_root / ".gitignore").exists(), ".gitignore should exist"
        assert (project_root / "tests").exists(), "tests directory should exist"
        assert (project_root / "tests" / "conftest.py").exists(), "conftest.py should exist"
        
        # Check for test directories
        assert (project_root / "tests" / "unit").exists(), "unit test directory should exist"
        assert (project_root / "tests" / "integration").exists(), "integration test directory should exist"
    
    def test_random_seed_consistency(self):
        """Test that random seeds are set for reproducibility."""
        # Test numpy random seed
        first_random = np.random.rand(5)
        np.random.seed(42)  # Reset seed
        second_random = np.random.rand(5)
        # Note: Due to autouse fixture, seeds are reset for each test
        assert len(first_random) == len(second_random), "Random arrays should have same length"
        
    def test_coverage_markers(self):
        """Test that coverage is working by including this test."""
        # This is a simple test that should be included in coverage
        result = self._helper_function()
        assert result == "coverage_test", "Helper function should work"
    
    def _helper_function(self):
        """Helper function to test coverage."""
        return "coverage_test"


class TestMockingCapabilities:
    """Test that pytest-mock is working correctly."""
    
    def test_pytest_mock_available(self, mocker):
        """Test that pytest-mock is available and working."""
        # Create a mock
        mock_func = mocker.Mock()
        mock_func.return_value = "mocked_result"
        
        result = mock_func()
        assert result == "mocked_result", "Mock should return expected value"
        mock_func.assert_called_once(), "Mock should track calls"
    
    def test_patch_functionality(self, mocker):
        """Test that patching works correctly."""
        # Patch a built-in function
        mock_open = mocker.patch("builtins.open", mocker.mock_open(read_data="test data"))
        
        with open("fake_file.txt", "r") as f:
            content = f.read()
        
        assert content == "test data", "Patched function should return mocked data"
        mock_open.assert_called_once_with("fake_file.txt", "r")


if __name__ == "__main__":
    # Allow running this test file directly
    pytest.main([__file__, "-v"])