import keras
import pytest


@pytest.fixture(autouse=True)
def deterministic_seed():
    keras.utils.set_random_seed(7)
