"""
API Flask pour la prédiction des maladies cardiovasculaires
Serveur backend pour l'application web
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import joblib
import os

app = Flask(__name__)
CORS(app)  # Permettre les requêtes cross-origin

# Variables globales pour le modèle et le scaler
model = None
scaler = None
feature_names = None

def train_and_save_model():
    """Entraîner le modèle et le sauvegarder"""
    print("Entraînement du modèle...")
    
    # Charger les données
    df = pd.read_csv('heart.csv')
    
    # Préparation des données
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Sauvegarder les noms des features
    global feature_names
    feature_names = X.columns.tolist()
    
    # Normalisation
    global scaler
    scaler = StandardScaler()
    
    # Identifier les colonnes à normaliser
    cols_to_scale = ['chol', 'trestbps', 'age', 'thalach', 'oldpeak']
    cols_to_scale = [col for col in cols_to_scale if col in X.columns]
    
    X[cols_to_scale] = scaler.fit_transform(X[cols_to_scale])
    
    # Division train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Entraînement du modèle
    global model
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=5,
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # Évaluation
    train_score = model.score(X_train, y_train)
    test_score = model.score(X_test, y_test)
    
    print(f"Score d'entraînement : {train_score:.4f}")
    print(f"Score de test : {test_score:.4f}")
    
    # Sauvegarder le modèle et le scaler
    joblib.dump(model, 'heart_disease_model.pkl')
    joblib.dump(scaler, 'scaler.pkl')
    joblib.dump(feature_names, 'feature_names.pkl')
    
    print("Modèle sauvegardé avec succès!")
    return model, scaler

def load_model():
    """Charger le modèle sauvegardé"""
    global model, scaler, feature_names
    
    try:
        if os.path.exists('heart_disease_model.pkl'):
            model = joblib.load('heart_disease_model.pkl')
            scaler = joblib.load('scaler.pkl')
            feature_names = joblib.load('feature_names.pkl')
            print("Modèle chargé avec succès!")
        else:
            print("Modèle non trouvé, entraînement en cours...")
            model, scaler = train_and_save_model()
    except Exception as e:
        print(f"Erreur lors du chargement : {e}")
        print("Réentraînement du modèle...")
        model, scaler = train_and_save_model()

# Charger le modèle au démarrage
load_model()

@app.route('/')
def home():
    """Page d'accueil"""
    return jsonify({
        'message': 'API de prédiction des maladies cardiovasculaires',
        'version': '1.0',
        'endpoints': {
            '/predict': 'POST - Faire une prédiction',
            '/model-info': 'GET - Informations sur le modèle',
            '/health': 'GET - Vérifier l\'état de l\'API'
        }
    })

@app.route('/health')
def health_check():
    """Vérifier l'état de l'API"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'scaler_loaded': scaler is not None
    })

@app.route('/model-info')
def model_info():
    """Informations sur le modèle"""
    if model is None:
        return jsonify({'error': 'Modèle non chargé'}), 500
    
    return jsonify({
        'model_type': type(model).__name__,
        'n_features': len(feature_names),
        'features': feature_names,
        'n_estimators': model.n_estimators if hasattr(model, 'n_estimators') else 'N/A',
        'feature_importances': dict(zip(feature_names, 
                                       model.feature_importances_.tolist())) if hasattr(model, 'feature_importances_') else {}
    })

@app.route('/predict', methods=['POST'])
def predict():
    """Endpoint de prédiction"""
    try:
        # Récupérer les données JSON
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'Aucune donnée fournie'}), 400
        
        # Vérifier que toutes les features sont présentes
        missing_features = [f for f in feature_names if f not in data]
        if missing_features:
            return jsonify({
                'error': 'Features manquantes',
                'missing': missing_features
            }), 400
        
        # Créer un DataFrame avec les données
        input_data = pd.DataFrame([data])
        
        # S'assurer que l'ordre des colonnes est correct
        input_data = input_data[feature_names]
        
        # Normaliser les colonnes nécessaires
        cols_to_scale = ['chol', 'trestbps', 'age', 'thalach', 'oldpeak']
        cols_to_scale = [col for col in cols_to_scale if col in input_data.columns]
        
        if cols_to_scale:
            input_data[cols_to_scale] = scaler.transform(input_data[cols_to_scale])
        
        # Faire la prédiction
        prediction = model.predict(input_data)[0]
        prediction_proba = model.predict_proba(input_data)[0]
        
        # Calculer la confiance
        confidence = max(prediction_proba) * 100
        risk_probability = prediction_proba[1] * 100  # Probabilité de maladie
        
        # Déterminer le niveau de risque
        if risk_probability < 30:
            risk_level = 'Faible'
            risk_color = 'green'
        elif risk_probability < 60:
            risk_level = 'Modéré'
            risk_color = 'orange'
        else:
            risk_level = 'Élevé'
            risk_color = 'red'
        
        # Préparer la réponse
        response = {
            'prediction': int(prediction),
            'has_disease': bool(prediction == 1),
            'risk_probability': round(risk_probability, 2),
            'confidence': round(confidence, 2),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'probabilities': {
                'no_disease': round(prediction_proba[0] * 100, 2),
                'disease': round(prediction_proba[1] * 100, 2)
            },
            'recommendation': get_recommendation(risk_probability, data)
        }
        
        return jsonify(response)
    
    except Exception as e:
        return jsonify({
            'error': 'Erreur lors de la prédiction',
            'details': str(e)
        }), 500

def get_recommendation(risk_prob, patient_data):
    """Générer des recommandations personnalisées"""
    recommendations = []
    
    if risk_prob > 60:
        recommendations.append("⚠️ Consultez immédiatement un cardiologue")
        recommendations.append("📋 Faites un bilan cardiaque complet")
    elif risk_prob > 30:
        recommendations.append("👨‍⚕️ Consultez votre médecin pour un suivi")
        recommendations.append("📊 Surveillez régulièrement votre tension et cholestérol")
    else:
        recommendations.append("✅ Continuez vos bonnes habitudes de vie")
        recommendations.append("🏃 Maintenez une activité physique régulière")
    
    # Recommandations spécifiques basées sur les données
    if int(patient_data.get('chol', 0)) > 240:
        recommendations.append("🥗 Adoptez un régime pauvre en cholestérol")
    
    if int(patient_data.get('trestbps', 0)) > 140:
        recommendations.append("💊 Surveillez votre pression artérielle")
    
    if patient_data.get('fbs') == '1':
        recommendations.append("🩸 Contrôlez votre glycémie régulièrement")
    
    if patient_data.get('exang') == '1':
        recommendations.append("⚡ Évitez les efforts intenses sans avis médical")
    
    return recommendations

@app.route('/batch-predict', methods=['POST'])
def batch_predict():
    """Prédiction pour plusieurs patients"""
    try:
        data = request.get_json()
        
        if not isinstance(data, list):
            return jsonify({'error': 'Format attendu : liste de patients'}), 400
        
        results = []
        for patient in data:
            # Créer une requête fictive pour chaque patient
            request_mock = type('Request', (), {'get_json': lambda: patient})()
            
            # Utiliser la fonction predict
            pred_response = predict()
            results.append(pred_response.get_json())
        
        return jsonify({
            'total_patients': len(data),
            'results': results
        })
    
    except Exception as e:
        return jsonify({
            'error': 'Erreur lors des prédictions multiples',
            'details': str(e)
        }), 500

@app.route('/retrain', methods=['POST'])
def retrain():
    """Réentraîner le modèle (nécessite authentification en production)"""
    try:
        train_and_save_model()
        return jsonify({
            'status': 'success',
            'message': 'Modèle réentraîné avec succès'
        })
    except Exception as e:
        return jsonify({
            'error': 'Erreur lors du réentraînement',
            'details': str(e)
        }), 500

@app.errorhandler(404)
def not_found(e):
    return jsonify({'error': 'Endpoint non trouvé'}), 404

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Erreur interne du serveur'}), 500

if __name__ == '__main__':
    print("=" * 60)
    print("API de Prédiction des Maladies Cardiovasculaires")
    print("=" * 60)
    print("\nEndpoints disponibles :")
    print("  GET  /              - Page d'accueil")
    print("  GET  /health        - Vérifier l'état")
    print("  GET  /model-info    - Info sur le modèle")
    print("  POST /predict       - Faire une prédiction")
    print("  POST /batch-predict - Prédictions multiples")
    print("  POST /retrain       - Réentraîner le modèle")
    print("\nServeur démarré sur http://localhost:5000")
    print("=" * 60)
    
    # Démarrer le serveur
    app.run(debug=True, host='0.0.0.0', port=5000)