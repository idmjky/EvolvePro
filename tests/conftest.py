"""
Shared pytest fixtures for EvolvePro testing.
"""
import tempfile
import shutil
import os
from pathlib import Path
import pytest
import pandas as pd
import numpy as np
import torch
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
from Bio import SeqIO
from io import StringIO


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    temp_dir = tempfile.mkdtemp()
    yield temp_dir
    shutil.rmtree(temp_dir)


@pytest.fixture
def temp_file():
    """Create a temporary file for testing."""
    temp_file = tempfile.NamedTemporaryFile(delete=False)
    temp_file.close()
    yield temp_file.name
    try:
        os.unlink(temp_file.name)
    except (OSError, FileNotFoundError):
        pass


@pytest.fixture
def sample_protein_sequence():
    """Sample protein sequence for testing."""
    return "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKRQTLGQHDFSAGEGLYTHMKALRPDEDRLSPLHSVYVDQWDWERVMGDGERQFSTLKSTVEAIWAGIKATEAAVSEEFGLAPFLPDQIHFVHSQELLSRYPDLDAKGRERAIAKDLGAVFLVGIGGKLSDGHRHDVRAPDYDDWUQTPYRTEHGGQYVPMNQVYGMAADGDFYVEVRKDLNKFATAKHQVDFFAKLAFASVVGQNGGDFDLKGVSQTVGIAHSMIKNGEFGYIRTHIHQLYKAAKLKGVYKTSMREQQRAVPEQSKQVIGGAVELSKNGIHAGQLGSPVAGGAEEQTFLGQVEQPLFHKDLIKHKRDGASAAKAMLDLNGLNYAHQHNIWEELVTVVRAAGMGHAGAKGRKDVYVCNQKDTKLSSRAGTGMADMLMKAKFDAQQDEKKGISIQIGGNYDMISQRGGRLNLDEILAKVDGEEKRAIELLMTRVLLLDGEEAGVGAAPDEATKLDGASVFHIVFGKRAAVVVCDNAADVVVVGVLDIPMDQKAGIVAIFGKKALEDFIKSNGVSGQEKQAEEAGSDVRTFVGSGELITTKGPSGKGHYVAAVEEGEITVDVEEQRKRLEAGSKVSASLAEAQYGYDKVEAHGRYLDVTDSNAEMSSPPVGIKIMGLGVGHIPKDYTSSLHEVQGSLFVDVDDDNIDGGGGFVPVQAAKGFKLIKEELGGTGVMTGKKLHAIIDEEFRPKGQAVYVFSEGVYQEKIDMFQDVLNEAGGEILKDLTQDPVEQKPKLAQFEKLDLKLKLKDLGGLAYVTRKSKFIDTMIQGDKHGEITVTSKGDKGLKGFGVKFSKDLKGDVLDRQEAAGMEGVRKMFISEGDDRLDKLGYQVQAIGVQSEGSKMQGIHDLFTGKDGTICDVEQKRGGRKQQKGMLQPELQEEQGDFIIKESGSEVFEQATVRQATQRVRTEVHSSSKRRAGTEGIASMFMLQYTGQKLEERLGILLEEKSKRDPTLEKGDGKRKNGTKVLGKSSQKQGMFTRSFEKKGLVFQGTNQVPNGKGKLQGKPGSNEEAQDQKGFIDGDKQTKYIGGGNSKKAQKVDIIQGDEEGSGEADNPGGAGDKDRKVGLGKDRDKRDAGEEEEQKKKQLQMKGTCNGQIDKDLGGKGAVVTIKEDLIQASGDGKTIAEANKGTGMEGDKLRKGKLSGQQLNILARKSNHQQKSMYLAIKGKDGDMVQKRDATDGKQKVEEAQGKGSLLGDNSGSAEDGGTKDKKGQEAADGGLGGTGGKKGPQRAGLQGVTATKTTADGGPGTDGTEAGVEGSRSGQPKGTEGAANKGVNNDGSSLAAEGDKVVDVDFHAQEDKRRMDMKLQIADDAKLSQQAIKKQQGKAAQGLGGNMGQANGDAADHIKIGAGVTSKTDKMDSAKKRADYKDGRIAAGIRNQCGVNMVGTGAVYQGQNQKQGEGLLLQASGDKLVTGGEKQLLDGKSTNGQGPVGMGAAKGDNNAGGEQRSKGKVMEGVNQGKQKQGKNGSGQAAAAAAKAEAIDNNLIIINAYGQKGKDKTGGGKAANTGAAQGGEAATAAGKGQLLVAGLGKTGGTKKKQAAEAGQGLAEQAAVKALLDDGKMSGQQQVQGGGKEAADDKVKQAAGAMAKVVGTSNMFQRKQKQGIEATGAADEKKQGGPAQLVAGGKQAAGGRAGKGGQAKAGAAGAKKQDAMAAGAGKGQGAQAKAGAKESGKKGQGSGLKANGLGTLQDAAQRKAKVAAGLGDGGKQATDDAAKGGEKQGGKAAGAAKNWWARRQGKKGQTAAAAQHKRQKRNMRNNLQGDKQMKQQLQGDNGAGAGRGAGAEAAGQKAKKEGKKQAAQNKKGQAATGAAKGLGAQGGKKASAGNNMGGQKRRGNDKDSDGNKAGAMAAGAGAGEGGKGGQAQLGNGNNNAAAEQQAIKQSQIGGQKATGAAQQGAAAGQAKAGATGGTTAGKQKANMSGMAAKNADAMDAGNVAQGAIAGGRSAADAAKKGEAKQGEAAAGQAIKQRQIMKGDSKDQKMGQLGAEGARGAGAGEEKKKDKQAAGGQKGKMVAGSQAAGQAGKNGNGNAGDGAKSAGAAAGAAEGQALQAAAGETAGDAKGVGQGAQAAAKAAKNIGAEAGQAAGKGMKGNGGGSAGAAGQAIKGQEGKTGDGKKDNAAAAGDGGEEKNMVQGAGAKQGKKAASAAAGQAAGKAAGQAMGGKQAQESGQAGKGQGGEGQANKGAAAKTDGSKDGKKKAAGEKQGAGGKAQGVSAGAAGEKGEGQAGQAGQKARQSKAGGNKGQSGGQQVAGVGDNAGQGGAGGQAGKASGKAAGAAKQGKQGKQGEGKKGKGGGNEKQAIKGQVAAGQGSGGQSALAKEGGQAGAKEAKGQAGKQAGDQAQGDAMGTGNDAAAGQAKKGKQGGAANGSGGKAAQGGQGQKGDAGQAGVNGAAGAGANAGGQAGDAGNAGDQAAQGDANQAGAGAGGQAAGAKMQGAKGDKQNSSSAKRQVAGDAGQQAEKMQAAGAQGEKRFAGAQGQKDGAGKGAGADGKQGKDDQAGAGQGEKQGKGGQAEKNQGGQKSAGKQGKAGDGKQGAEKDAGGQAQNDKGQQAIKQQQGKEQEVLGDLLEQGQAGSNQQAIGQQAGGGNQAGQGAGGQGQSVKGAAGQATGAAKEGSAGAADDAAGQAAGRAGQQGQGKKQGAEASGAAEAGQGKAGKQAAGQAGGGQGAGEQGKAAGQAGGNQGKAGQGAEKGAGGQSAKGEAGQGAQGDQAGGLGGQSGQGQGAGAGQGQAGQGADDAGKESSEAAGQAGQGAEGKAAGQGGKQGAAAQGQAQGKAEAAGQGKQGQAQGAQKQQGNQAGEKKQANGGQGAAAAGGGKQAHGNQAGQAQGNQAGEAKKQGASGDAGEAAGQQGQNVGAGQAGKQAAGDQGQAGAGQGAGGQGQAGGQGGQAGDGGNAKQAQGKQGGGNQQQQAGQGAAGQGAGQAGEKEQAKEAAGQGQGQAIEGGKAGEQAKEGSAGQGAGQSKESGEQAGQAGQNEGGAGDAGQAGQAKAGQKGDAGQAGAKQGQAGGGAGQAGQAQEAKQEGSAEQAGEQGGKQSGNDGQAGQEGAGKGGKQSGAGQAGQGQGAAGQKGAAGAGQGGEAKQGKEAGSEAGQAGQGAAGQGQAAGEQAQEAKGEAGQAGGQAAGEAAQQGQAAGQAKEAKQQGQAGQGQAAGQSGQGQGAAGQGQGAAGQGQGAAGQAKGQAAGEQAKEAAGQAAGQAGAAGGQAAGQTAKGEAGQAGGQAAGEAAGQAAGQAGQAAGQ"


@pytest.fixture
def sample_fasta_content():
    """Sample FASTA file content for testing."""
    return """>test_protein_1
MKLLLTLVVVTIVFGFHDDHHDDHHDHDHDHDHDHDHDHDHDHD
>test_protein_2
MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGT
"""


@pytest.fixture
def sample_fasta_file(temp_dir, sample_fasta_content):
    """Create a sample FASTA file for testing."""
    fasta_path = os.path.join(temp_dir, "sample.fasta")
    with open(fasta_path, "w") as f:
        f.write(sample_fasta_content)
    return fasta_path


@pytest.fixture
def sample_embeddings_data():
    """Sample embeddings data for testing."""
    return np.random.rand(10, 1280)  # ESM2-15B typical embedding size


@pytest.fixture
def sample_labels_data():
    """Sample labels DataFrame for testing."""
    data = {
        'sequence': ['seq1', 'seq2', 'seq3', 'seq4', 'seq5'],
        'mutation': ['A1V', 'B2G', 'C3D', 'D4E', 'E5F'],
        'fitness': [0.1, 0.2, 0.3, 0.4, 0.5],
        'round': [1, 1, 1, 2, 2]
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_csv_file(temp_dir, sample_labels_data):
    """Create a sample CSV file with labels data."""
    csv_path = os.path.join(temp_dir, "sample_labels.csv")
    sample_labels_data.to_csv(csv_path, index=False)
    return csv_path


@pytest.fixture
def sample_experimental_data():
    """Sample experimental data for testing."""
    data = {
        'mutation': ['WT', 'A1V', 'B2G', 'C3D'],
        'fitness': [1.0, 0.8, 1.2, 0.6],
        'round': [0, 1, 1, 1]
    }
    return pd.DataFrame(data)


@pytest.fixture
def mock_torch_embeddings():
    """Mock PyTorch tensor embeddings."""
    return torch.randn(5, 1280)  # 5 sequences, 1280 features


@pytest.fixture
def sample_results_directory(temp_dir):
    """Create a sample results directory structure."""
    results_dir = os.path.join(temp_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    # Create subdirectories
    os.makedirs(os.path.join(results_dir, "embeddings"), exist_ok=True)
    os.makedirs(os.path.join(results_dir, "labels"), exist_ok=True)
    os.makedirs(os.path.join(results_dir, "predictions"), exist_ok=True)
    
    return results_dir


@pytest.fixture
def sample_model_config():
    """Sample model configuration for testing."""
    return {
        'model_type': 'RandomForest',
        'n_estimators': 100,
        'random_state': 42,
        'test_size': 0.2,
        'cv_folds': 5,
        'n_rounds': 3
    }


@pytest.fixture
def mock_sklearn_model():
    """Mock scikit-learn model for testing."""
    from unittest.mock import MagicMock
    model = MagicMock()
    model.fit.return_value = model
    model.predict.return_value = np.array([0.1, 0.2, 0.3])
    model.score.return_value = 0.85
    return model


@pytest.fixture
def sample_mutation_data():
    """Sample mutation data for testing."""
    mutations = []
    amino_acids = 'ACDEFGHIKLMNPQRSTVWY'
    
    for i in range(20):
        original = np.random.choice(list(amino_acids))
        position = np.random.randint(1, 100)
        new = np.random.choice([aa for aa in amino_acids if aa != original])
        mutations.append(f"{original}{position}{new}")
    
    return mutations


@pytest.fixture
def sample_sequence_record():
    """Sample BioPython SeqRecord for testing."""
    seq = Seq("MKLLLTLVVVTIVFGFHDDHHDDHHDHDHDHDHDHDHDHDHDHD")
    return SeqRecord(seq, id="test_seq", description="Test sequence")


@pytest.fixture
def cleanup_files():
    """Fixture to clean up generated files after tests."""
    files_to_cleanup = []
    
    def add_file(filepath):
        files_to_cleanup.append(filepath)
    
    yield add_file
    
    # Cleanup
    for filepath in files_to_cleanup:
        try:
            if os.path.isfile(filepath):
                os.remove(filepath)
            elif os.path.isdir(filepath):
                shutil.rmtree(filepath)
        except (OSError, FileNotFoundError):
            pass


@pytest.fixture
def suppress_warnings():
    """Suppress common warnings during testing."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=FutureWarning)
        warnings.simplefilter("ignore", category=UserWarning)
        yield


@pytest.fixture(autouse=True)
def set_random_seeds():
    """Set random seeds for reproducible tests."""
    np.random.seed(42)
    torch.manual_seed(42)
    import random
    random.seed(42)