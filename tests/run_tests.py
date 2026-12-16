#!/usr/bin/env python
"""Test runner for the AASIST3.1 model tests."""

import unittest
import os
import sys
import yaml
import argparse

# Add the root directory to the path so we can import the tests
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import the test modules
from tests.models.registry.test_registry import TestModelRegistry
from tests.models.ssl_encoders.test_encoders import TestWavLMEncoder
from tests.models.bridge.test_bridges import TestLinearBridge, TestMLPBridge
from tests.models.kan_aasist.test_model import TestKANAASIST
from tests.models.wrappers.test_wrappers import TestFullModel
from tests.data.test_augmentations import TestAugmentations
from tests.data.test_codec_utils import TestCodecUtils
from tests.data.datasets.test_base import TestBaseDataset
from tests.data.datasets.test_asvspoof import TestASVSpoofDataset
from tests.data.datasets.test_registry import TestDatasetRegistry


def load_test_config(config_path="tests/test_config.yaml"):
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)



def create_test_suite(config=None):
    """Create a test suite based on configuration."""
    if config is None:
        config = load_test_config()
    
    test_suite = unittest.TestSuite()
    
    # Model tests
    if config.get('models', {}).get('registry', True):
        test_suite.addTest(unittest.makeSuite(TestModelRegistry))
    
    if config.get('models', {}).get('ssl_encoders', True):
        test_suite.addTest(unittest.makeSuite(TestWavLMEncoder))
    
    if config.get('models', {}).get('bridge', True):
        test_suite.addTest(unittest.makeSuite(TestLinearBridge))
        test_suite.addTest(unittest.makeSuite(TestMLPBridge))
    
    if config.get('models', {}).get('kan_aasist', True):
        test_suite.addTest(unittest.makeSuite(TestKANAASIST))
    
    if config.get('models', {}).get('wrappers', True):
        test_suite.addTest(unittest.makeSuite(TestFullModel))
    
    # Data tests
    if config.get('data', {}).get('augmentations', True):
        test_suite.addTest(unittest.makeSuite(TestAugmentations))
    
    if config.get('data', {}).get('codec_utils', True):
        test_suite.addTest(unittest.makeSuite(TestCodecUtils))
    
    if config.get('data', {}).get('datasets', True):
        test_suite.addTest(unittest.makeSuite(TestBaseDataset))
        test_suite.addTest(unittest.makeSuite(TestASVSpoofDataset))
        test_suite.addTest(unittest.makeSuite(TestDatasetRegistry))
    
    return test_suite


def main():
    parser = argparse.ArgumentParser(description='Run AASIST3.1 tests')
    parser.add_argument('--config', '-c', default='tests/test_config.yaml',
                       help='Path to test configuration file')
    parser.add_argument('--models-only', action='store_true',
                       help='Run only model tests')
    parser.add_argument('--data-only', action='store_true',
                       help='Run only data tests')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Verbose output')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_test_config(args.config)
    
    # Override config based on command line arguments
    if args.models_only:
        config['data'] = {k: False for k in config.get('data', {})}
    elif args.data_only:
        config['models'] = {k: False for k in config.get('models', {})}
    
    if args.verbose:
        config['options']['verbosity'] = 2
    
    # Create and run test suite
    suite = create_test_suite(config)
    
    # Configure test runner
    runner_kwargs = {
        'verbosity': config['options'].get('verbosity', 2),
        'failfast': config['options'].get('failfast', False),
        'buffer': config['options'].get('buffer', True)
    }
    
    runner = unittest.TextTestRunner(**runner_kwargs)
    result = runner.run(suite)
    
    # Exit with appropriate code
    sys.exit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
