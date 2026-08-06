"""
CP-Detect AI — Run Script
Usage: python run.py
Login: doctor@cpdetect.ai / doctor123
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Auto-train if models not found
models_dir = os.path.join(os.path.dirname(__file__), 'models')
if not os.path.exists(os.path.join(models_dir, 'random_forest.pkl')):
    print("Training ML models from dataset...")
    try:
        exec(open(os.path.join(models_dir, 'train_models.py')).read())
    except Exception as e:
        print(f"Training failed: {e}. Using rule-based fallback.")

from app import app
if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print("=" * 55)
    print("  CP-Detect AI — Infant Cerebral Palsy Prediction")
    print("=" * 55)
    print(f"  URL    : http://localhost:{port}")
    print(f"  Login  : doctor@cpdetect.ai / doctor123")
    print("=" * 55)
    app.run(debug=False, port=port, host='0.0.0.0')
