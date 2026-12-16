#!/usr/bin/env python3
"""
Test script for all audio deepfake detection model wrappers
"""

import sys
import os
import json
import argparse
import tqdm

# Fix CUDA library path issue - ensure CUDA 12.x libraries are found
# This helps when some dependencies were compiled with CUDA 11.0 but system has CUDA 12.x

wav_path = "/home/kirill/mnt/users_4tb/datasets/synthetic_dysathria"
BATCH_SIZE_FACTOR = 1 # for 16 GB vRAM


def clean_imports(added_paths):
    """Clean up imported modules to avoid conflicts"""
    for path in added_paths:
        if path in sys.path:
            sys.path.remove(path)

    modules_to_remove = []
    for module_name in sys.modules:
        should_remove = False

        if module_name.startswith('fairseq'):
            should_remove = True
        elif any(name in module_name.lower() for name in ['model', 'conformer', 'wav2vec', 'utils', 'data_utils']):
            module_file = str(getattr(sys.modules[module_name], '__file__', ''))
            if not module_name.startswith('_') and 'site-packages' not in module_file:
                should_remove = True
        
        if should_remove:
            modules_to_remove.append(module_name)
    
    for module_name in modules_to_remove:
        try:
            del sys.modules[module_name]
        except:
            pass


def test_model(model_name, test_func):
    """Helper to test a model and handle errors"""
    print("="*80)
    print(f"Testing {model_name} Wrapper")
    print("="*80)
    try:
        test_func()
    except Exception as e:
        print(f"{model_name} test failed: {e}")
        import traceback
        traceback.print_exc()
    print()


def test_aasist3():
    """Test AASIST3 wrapper"""
    added_path = os.path.abspath("AASIST3")
    sys.path.insert(0, added_path)
    
    try:
        from aasist3_wrapper import AASIST3Wrapper
        
        wrapper = AASIST3Wrapper(device='cuda')
        try:
            wrapper.load_model()
        except Exception as e:
            print(f"Note: AASIST3 model cannot be loaded from HuggingFace: {e}")
            print("Skipping AASIST3 test (model weights not available online)")
            return
        
        results = wrapper.evaluate(wav_path, batch_size=int(BATCH_SIZE_FACTOR * 64))
        with open('aasist3_results.json', 'w') as f:
            json.dump(results, f, indent=4)


        
        print(f"\nProcessed {len(results)} files")
        for path, score in list(results.items())[:5]:
            filename = os.path.basename(path)
            print(f"{filename:40s} | Score: {score:.4f} | {'FAKE' if score > 0.5 else 'REAL'}")
        if len(results) > 5:
            print(f"... and {len(results) - 5} more files")
    finally:
        clean_imports([added_path])


def test_rescapsguard():
    """Test ResCapsGuard wrapper"""
    added_path = os.path.abspath("ResCapsGuard")
    sys.path.insert(0, added_path)
    
    try:
        from rescapsguard_wrapper import ResCapsGuardWrapper
        
        wrapper = ResCapsGuardWrapper(device='cuda')
        wrapper.load_model("/home/kirill/AASIST3.1/deepfake_models_for_comparison/models/ResCapsGuard/new_capsules_changed_sinc_layer.pth")
        results = wrapper.evaluate(wav_path, batch_size=int(8 *BATCH_SIZE_FACTOR))
        with open('rescapsguard_results.json', 'w') as f:
            json.dump(results, f, indent=4)

        print(f"\nProcessed {len(results)} files")
        for path, score in list(results.items())[:5]:
            filename = os.path.basename(path)
            print(f"{filename:40s} | Score: {score:.4f} | {'FAKE' if score > 0.5 else 'REAL'}")
        if len(results) > 5:
            print(f"... and {len(results) - 5} more files")
    finally:
        clean_imports([added_path])


def test_res2tcnguard():
    """Test Res2TCNGuard wrapper"""
    added_path = os.path.abspath("Res2TCNGuard")
    sys.path.insert(0, added_path)
    
    try:
        from res2tcnguard_wrapper import Res2TCNGuardWrapper
        
        wrapper = Res2TCNGuardWrapper(device='cuda')
        wrapper.load_model("/home/kirill/AASIST3.1/deepfake_models_for_comparison/models/Res2TCNGuard/best_1.495.pth")
        results = wrapper.evaluate(wav_path, batch_size=int(BATCH_SIZE_FACTOR * 8))
        
        with open('res2tcnguard_results.json', 'w') as f:
            json.dump(results, f, indent=4)

        print(f"\nProcessed {len(results)} files")
        for path, score in list(results.items())[:5]:
            filename = os.path.basename(path)
            print(f"{filename:40s} | Score: {score:.4f} | {'FAKE' if score > 0.5 else 'REAL'}")
        if len(results) > 5:
            print(f"... and {len(results) - 5} more files")
    finally:
        clean_imports([added_path])


def test_tcm_add():
    """Test TCM_ADD wrapper"""
    added_path = os.path.abspath("tcm_add")
    sys.path.insert(0, added_path)
    
    try:
        from tcm_add_wrapper import TCMAddWrapper
        
        wrapper = TCMAddWrapper(device='cuda', xlsr_path='/home/kirill/AASIST3.1/deepfake_models_for_comparison/models/tcm_add/weights/xlsr2_300m.pt')
        wrapper.load_model(model_path="/home/kirill/AASIST3.1/deepfake_models_for_comparison/models/tcm_add/weights/avg_5_best.pth")
        results = wrapper.evaluate(wav_path, batch_size=int(BATCH_SIZE_FACTOR * 2))
        

        print(f"\nProcessed {len(results)} files")
        for path, score in list(results.items())[:5]:
            filename = os.path.basename(path)
            print(f"{filename:40s} | Score: {score:.4f} | {'FAKE' if score > 0.5 else 'REAL'}")
        if len(results) > 5:
            print(f"... and {len(results) - 5} more files")
    finally:
        clean_imports([added_path])


def test_nes2net():
    """Test Nes2Net wrapper"""
    added_path = os.path.abspath("Nes2Net")
    sys.path.insert(0, added_path)

    try:
        from nes2net_wrapper import Nes2NetWrapper

        wrapper = Nes2NetWrapper(
            model_name='WavLM_Nes2Net',
            device='cuda'
        )
        wrapper.load_model(model_path="Nes2Net/weights/WavLM_Nes2Net_e54_seed42_valid0.03359051995564846.pt")
        results = wrapper.evaluate(wav_path, batch_size=int(BATCH_SIZE_FACTOR * 8))

        with open('nes2net_results.json', 'w') as f:
            json.dump(results, f, indent=4)

        print(f"\nProcessed {len(results)} files")
        for path, score in list(results.items())[:5]:
            filename = os.path.basename(path)
            print(f"{filename:40s} | Score: {score:.4f} | {'FAKE' if score > 0.5 else 'REAL'}")
        if len(results) > 5:
            print(f"... and {len(results) - 5} more files")
    finally:
        clean_imports([added_path])


def test_w2v2_300():
    """Test W2V2_300 wrapper"""
    added_path = os.path.abspath("w2v2_300_AITrust")
    sys.path.insert(0, added_path)
    
    try:
        from w2v2_300_wrapper import W2V2_300Wrapper
        
        wrapper = W2V2_300Wrapper(device='cuda')
        wrapper.load_model("DavidCombei/wav2vec2-xls-r-300m-deepfake-V1", return_logits=True)
        results = wrapper.evaluate(wav_path, batch_size=int(BATCH_SIZE_FACTOR * 16))
        
        with open('w2v2_300_results_0.json', 'w') as f:
            json.dump(results, f, indent=4)

    finally:
        clean_imports([added_path])


def test_w2v2_1b():
    """Test W2V2_1B wrapper"""
    added_path = os.path.abspath("w2v2_1b_AITrust")
    sys.path.insert(0, added_path)
    
    try:
        from w2v2_1b_wrapper import W2V2_1BWrapper
        
        wrapper = W2V2_1BWrapper(device='cuda')
        wrapper.load_model("/home/basil/.cache/huggingface/hub/models--DavidCombei--wav2vec2-xls-r-1b-DeepFake-AI4TRUST/snapshots/68fc6ece64c87b83a115255875150a431d65a93f",return_logits=True)
        results = wrapper.evaluate(wav_path, batch_size=int(BATCH_SIZE_FACTOR * 8))
        with open('w2v2_1b_results.json', 'w') as f:
            json.dump(results, f, indent=4)

        
        print(f"\nProcessed {len(results)} files")
        for path, score in list(results.items())[:5]:
            filename = os.path.basename(path)
            print(f"{filename:40s} | Score: {score:.4f} | {'FAKE' if score > 0.5 else 'REAL'}")
        if len(results) > 5:
            print(f"... and {len(results) - 5} more files")
    finally:
        clean_imports([added_path])


def test_sls():
    """Test SLS wrapper"""
    added_path = os.path.abspath("SLSforASVspoof-2021-DF")
    sys.path.insert(0, added_path)
    
    try:
        from sls_wrapper import SLSWrapper
        
        wrapper = SLSWrapper(device='cuda', xlsr_path="/home/basil/audio_deepfakes/models/AASIST3.1/df_models/models/SLSforASVspoof-2021-DF/weights/xlsr2_300m.pt")
        wrapper.load_model(model_path="/home/basil/audio_deepfakes/models/AASIST3.1/df_models/models/SLSforASVspoof-2021-DF/weights/MMpaper_model.pth")
        results = wrapper.evaluate(wav_path, batch_size=int(BATCH_SIZE_FACTOR * 8))
        
        with open('sls_results_0.json', 'w') as f:
            json.dump(results, f, indent=4)

        print(f"\nProcessed {len(results)} files")
        for path, score in list(results.items())[:5]:
            filename = os.path.basename(path)
            print(f"{filename:40s} | Score: {score:.4f} | {'FAKE' if score > 0.5 else 'REAL'}")
        if len(results) > 5:
            print(f"... and {len(results) - 5} more files")
    finally:
        clean_imports([added_path])


def test_ssl_aasist():
    """Test SSL_Anti-spoofing (AASIST) wrapper"""
    added_path = os.path.abspath("SSL_Anti-spoofing")
    sys.path.insert(0, added_path)
    
    try:
        from sls_aasist_wrapper import SLSWrapper as SSLAASISTWrapper
        
        wrapper = SSLAASISTWrapper(
            device='cuda',
            xlsr_path="/home/basil/audio_deepfakes/models/AASIST3.1/df_models/models/SSL_Anti-spoofing/weights/xlsr2_300m.pt"
        )
        wrapper.load_model(
            model_path="/home/basil/audio_deepfakes/models/AASIST3.1/df_models/models/SSL_Anti-spoofing/weights/Best_LA_model_for_DF.pth"
        )
        results = wrapper.evaluate(wav_path, batch_size=int(BATCH_SIZE_FACTOR * 8))
        
        with open('ssl_aasist_results.json', 'w') as f:
            json.dump(results, f, indent=4)

        print(f"\nProcessed {len(results)} files")
        for path, score in list(results.items())[:5]:
            filename = os.path.basename(path)
            print(f"{filename:40s} | Score: {score:.4f} | {'FAKE' if score > 0.5 else 'REAL'}")
        if len(results) > 5:
            print(f"... and {len(results) - 5} more files")
    finally:
        clean_imports([added_path])


if __name__ == "__main__":
    # Map model names to their test functions
    model_tests = {
        "aasist3": test_aasist3,
        "caps": test_rescapsguard,
        "tcn": test_res2tcnguard,
        "tcm": test_tcm_add,
        "nes2net": test_nes2net,
        "w2v300": test_w2v2_300,
        "w2v1": test_w2v2_1b,
        "sls": test_sls,
        "ssl_aasist": test_ssl_aasist,
    }
    
    parser = argparse.ArgumentParser(
        description="Test audio deepfake detection model wrappers",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=f"Available models: {', '.join(sorted(model_tests.keys()))}"
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=list(model_tests.keys()),
        help="Name of the model to test"
    )
    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List all available models and exit"
    )
    
    args = parser.parse_args()
    
    if args.list_models:
        print("Available models:")
        for model_name in sorted(model_tests.keys()):
            print(f"  - {model_name}")
        sys.exit(0)
    
    if not args.model:
        parser.error("--model is required (use --list-models to see available models)")
    
    # Run the selected model test
    test_func = model_tests[args.model]
    test_model(args.model, test_func)
    
    print("="*80)
    print("Test completed!")
    print("="*80)

