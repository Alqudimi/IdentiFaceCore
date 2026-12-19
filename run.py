#!/usr/bin/env python3
"""
Alqudimi Technology - IdentiFaceCore
جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا

Main entry point for IdentiFaceCore face recognition system.
Provides command-line interface for running the system in different modes.
"""

import argparse
import sys
import os
import logging
from pathlib import Path

# Add backend directory to Python path
backend_dir = Path(__file__).parent / "backend"
sys.path.insert(0, str(backend_dir))

from backend.config import Config
from backend.utils import setup_logging
from backend.system_manager import SystemManager

def run_server():
    """Run the Flask API server."""
    try:
        # Import Flask app
        from backend.app import app, initialize_system
        
        # Initialize system
        if initialize_system():
            logger.info(f"Starting IdentiFaceCore server on {Config.FLASK_HOST}:{Config.FLASK_PORT}")
            app.run(
                host=Config.FLASK_HOST,
                port=Config.FLASK_PORT,
                debug=Config.FLASK_DEBUG
            )
        else:
            logger.error("Failed to initialize system. Exiting.")
            sys.exit(1)
            
    except Exception as e:
        logger.error(f"Failed to start server: {str(e)}")
        sys.exit(1)

def run_benchmark(test_data_path: str = None):
    """Run system benchmarks."""
    try:
        from backend.evaluation_metrics import BenchmarkSuite

        # Initialize system
        system_manager = SystemManager()
        if not system_manager.initialize():
            logger.error("Failed to initialize system for benchmarking")
            sys.exit(1)

        # Create benchmark suite
        benchmark = BenchmarkSuite(system_manager)

        if test_data_path and os.path.exists(test_data_path):
            logger.info(f"Running benchmarks with test data from {test_data_path}")
            benchmark.run_with_dataset(test_data_path)
        else:
            logger.warning("No test data provided. Running basic system checks...")
            benchmark.run_basic_checks()

        # Generate report
        report = benchmark.generate_benchmark_report("benchmark_report.json")
        logger.info("Benchmark completed. Report saved to benchmark_report.json")

        # Cleanup
        system_manager.shutdown()

    except Exception as e:
        logger.error(f"Benchmark failed: {str(e)}")
        sys.exit(1)

def run_threshold_tuning(test_pairs_path: str):
    """Run threshold tuning analysis."""
    try:
        from backend.threshold_tuning import ThresholdTuner
        import json

        if not os.path.exists(test_pairs_path):
            logger.error(f"Test pairs file not found: {test_pairs_path}")
            sys.exit(1)

        # Initialize system
        system_manager = SystemManager()
        if not system_manager.initialize():
            logger.error("Failed to initialize system for threshold tuning")
            sys.exit(1)

        # Create threshold tuner
        tuner = ThresholdTuner(similarity_metric=Config.SIMILARITY_METRIC)

        # Load genuine/impostor pairs from a JSON file with the shape:
        # {"genuine": [[emb1, emb2], ...], "impostor": [[emb1, emb2], ...]}
        with open(test_pairs_path, "r", encoding="utf-8") as fh:
            pairs = json.load(fh)

        genuine = pairs.get("genuine", [])
        impostor = pairs.get("impostor", [])

        if not genuine or not impostor:
            logger.error(
                "Test pairs file must contain non-empty 'genuine' and "
                "'impostor' lists")
            sys.exit(1)

        for e1, e2 in genuine:
            tuner.add_genuine_pair(e1, e2)
        for e1, e2 in impostor:
            tuner.add_impostor_pair(e1, e2)

        logger.info(
            f"Loaded {len(genuine)} genuine and {len(impostor)} "
            f"impostor pairs from {test_pairs_path}")

        # Find optimal threshold
        optimal_threshold, metrics = tuner.find_optimal_threshold("eer")
        logger.info(f"Optimal threshold (EER): {optimal_threshold:.4f}")
        logger.info(f"EER: {metrics['eer']:.4f}")
        logger.info(f"Accuracy: {metrics['accuracy']:.4f}")

        # Generate analysis report
        report = tuner.generate_threshold_analysis_report("threshold_analysis.json")
        logger.info("Threshold analysis completed. Report saved to threshold_analysis.json")

        # Cleanup
        system_manager.shutdown()

    except Exception as e:
        logger.error(f"Threshold tuning failed: {str(e)}")
        sys.exit(1)

def run_interactive():
    """Run interactive mode for testing."""
    try:
        # Initialize system
        system_manager = SystemManager()
        if not system_manager.initialize():
            logger.error("Failed to initialize system")
            sys.exit(1)
        
        logger.info("IdentiFaceCore Interactive Mode")
        logger.info("System initialized successfully")
        logger.info("Type 'help' for available commands, 'quit' to exit")
        
        while True:
            try:
                command = input("\nIdentiFaceCore> ").strip().lower()
                
                if command == "quit" or command == "exit":
                    break
                elif command == "help":
                    print("Available commands:")
                    print("  status    - Show system status")
                    print("  switch    - Switch face recognition library")
                    print("  detector  - Switch face detector")
                    print("  stats     - Show database statistics")
                    print("  help      - Show this help")
                    print("  quit      - Exit interactive mode")
                elif command == "status":
                    status = system_manager.get_system_status()
                    for key, value in status.items():
                        print(f"  {key}: {value}")
                elif command == "switch":
                    current = system_manager.current_library
                    new_lib = "DeepFace" if current == "InsightFace" else "InsightFace"
                    print(f"Switching from {current} to {new_lib}...")
                    if system_manager.switch_face_recognizer(new_lib):
                        print(f"Successfully switched to {new_lib}")
                    else:
                        print("Failed to switch library")
                elif command == "detector":
                    current = system_manager.current_detector
                    new_det = "RetinaFace" if current == "MTCNN" else "MTCNN"
                    print(f"Switching from {current} to {new_det}...")
                    if system_manager.switch_face_detector(new_det):
                        print(f"Successfully switched to {new_det}")
                    else:
                        print("Failed to switch detector")
                elif command == "stats":
                    if system_manager.milvus_client:
                        stats = system_manager.milvus_client.get_collection_stats()
                        for key, value in stats.items():
                            print(f"  {key}: {value}")
                    else:
                        print("Milvus client not available")
                else:
                    print(f"Unknown command: {command}. Type 'help' for available commands.")
                    
            except KeyboardInterrupt:
                break
            except Exception as e:
                print(f"Error: {str(e)}")
        
        # Cleanup
        system_manager.shutdown()
        logger.info("Interactive mode ended")
        
    except Exception as e:
        logger.error(f"Interactive mode failed: {str(e)}")
        sys.exit(1)

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="IdentiFaceCore - Advanced Face Recognition System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py server                    # Run API server
  python run.py benchmark                 # Run system benchmarks
  python run.py threshold data.json       # Run threshold tuning
  python run.py interactive               # Run interactive mode
        """
    )
    
    parser.add_argument(
        "mode",
        choices=["server", "benchmark", "threshold", "interactive"],
        help="Operation mode"
    )
    
    parser.add_argument(
        "data_path",
        nargs="?",
        help="Path to test data file (for benchmark/threshold modes)"
    )
    
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        default="INFO",
        help="Logging level (default: INFO)"
    )
    
    parser.add_argument(
        "--log-file",
        help="Log file path (default: logs/identifacecore.log)"
    )
    
    args = parser.parse_args()
    
    # Setup logging
    global logger
    log_file = args.log_file or Config.LOG_FILE
    logger = setup_logging(args.log_level, log_file)
    
    # Print banner
    print("=" * 60)
    print("IdentiFaceCore - Advanced Face Recognition System")
    print("Alqudimi Technology")
    print("جميع الحقوق محفوظة لشركة القديمي للتكنولوجيا")
    print("=" * 60)
    
    # Run based on mode
    if args.mode == "server":
        run_server()
    elif args.mode == "benchmark":
        run_benchmark(args.data_path)
    elif args.mode == "threshold":
        if not args.data_path:
            logger.error("Test data path required for threshold tuning mode")
            sys.exit(1)
        run_threshold_tuning(args.data_path)
    elif args.mode == "interactive":
        run_interactive()

if __name__ == "__main__":
    main()

