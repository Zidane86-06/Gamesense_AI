"""
Master script to train the game success prediction model
"""

import sys
import os

# Add src directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

print("""
╔═══════════════════════════════════════════════════════════════╗
║                                                               ║
║        🎮 LEVEL UP ANALYTICS - MODEL TRAINING 🎮              ║
║                                                               ║
║           Video Game Success Prediction Model                ║
║                                                               ║
╚═══════════════════════════════════════════════════════════════╝
""")

# Check if preprocessed data exists
if not os.path.exists('data/processed/games_preprocessed.csv'):
    print("❌ Error: Preprocessed data not found!")
    print("   Please run preprocessing first:")
    print("   python run_preprocessing.py")
    sys.exit(1)

print("\n📋 MODEL TRAINING PIPELINE")
print("=" * 70)
print("This will:")
print("  1. Load preprocessed data")
print("  2. Prepare features for machine learning")
print("  3. Train multiple ML models (Linear, RF, XGBoost, LightGBM)")
print("  4. Compare model performance")
print("  5. Select and save the best model")
print("  6. Generate evaluation visualizations")
print("=" * 70)

input("\n⏸️  Press Enter to start training...")

# Import and run training
try:
    # Import training module
    from train_model import GameSuccessPredictor
    
    print("\n🚀 Starting training...")
    
    predictor = GameSuccessPredictor()
    predictor.run_full_pipeline()
    
    print("\n" + "=" * 70)
    print("🎉 TRAINING COMPLETE!")
    print("=" * 70)
    
    print("\n📁 Generated Files:")
    print("   ✓ models/best_model.pkl          - Trained model")
    print("   ✓ models/scaler.pkl              - Feature scaler")
    print("   ✓ models/feature_names.json      - Feature list")
    print("   ✓ models/model_metadata.json     - Model info")
    print("   ✓ models/model_evaluation.png    - Performance plots")
    
    print("\n🎯 Model Performance:")
    print(f"   Model: {predictor.best_model_name}")
    print(f"   R² Score: {predictor.results[predictor.best_model_name]['test_r2']:.4f}")
    print(f"   RMSE: {predictor.results[predictor.best_model_name]['test_rmse']:.4f}")
    print(f"   MAE: {predictor.results[predictor.best_model_name]['test_mae']:.4f}")
    
    # Ask to run predictions
    print("\n" + "=" * 70)
    run_predict = input("\n🔮 Want to test predictions on example games? (y/n): ")
    
    if run_predict.lower() == 'y':
        print("\n" + "=" * 70)
        from predict_game import example_predictions
        example_predictions()
    
    print("\n" + "=" * 70)
    print("✅ ALL DONE! Your model is ready to use.")
    print("=" * 70)
    
    print("\n🚀 Next Steps:")
    print("   1. Review model_evaluation.png to see performance")
    print("   2. Run python src/predict_game.py to test predictions")
    print("   3. Build a Streamlit dashboard (coming next!)")
    print("   4. Add to your GitHub and portfolio")
    
except Exception as e:
    print(f"\n❌ Error during training: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)