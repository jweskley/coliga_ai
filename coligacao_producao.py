import pandas as pd
import joblib
import re
from scipy.sparse import hstack
from sklearn.metrics import classification_report, confusion_matrix  # Adicionado import necessário
from datetime import datetime

# Função de preprocessamento (igual ao treinamento)
def preprocessar_texto(texto):
    if pd.isna(texto):
        return ''
    texto = str(texto).lower()
    texto = re.sub(r'[^a-záàâãéèêíïóôõöúçñ\s]', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

# Função para extrair features específicas (igual ao treinamento)
def extrair_features_especificas(texto):
    features = {}
    texto_lower = texto.lower()
    
    palavras_sim = ['aspiracao', 'trach', 'care', 'secrecao', 'via', 'tqt', 'track', 'tot', 'evolui em vm', 'evolui em v.m', 'aspirar vas']
    for palavra in palavras_sim:
        features[f'tem_{palavra}'] = 1 if palavra in texto_lower else 0
    
    features['qtd_termos_respiratorios'] = sum([
        texto_lower.count('aspiracao'),
        texto_lower.count('secrecao'),
        texto_lower.count('via'),
        texto_lower.count('vas'),
        texto_lower.count('track'),
        texto_lower.count('trach')
    ])
    
    features['tamanho_texto'] = len(texto)
    features['qtd_palavras'] = len(texto.split())
    
    return features

# Carregar modelo e vetorizador
modelo = joblib.load('modelo_xgboost.pkl')
vectorizer = joblib.load('tfidf_vectorizer.pkl')

# Carregar dados de teste
df = pd.read_excel('Coliga_AI.xlsx')

# Identificar coluna de texto
coluna_texto = None
for col in df.columns:
    if 'DS_EVOLUCAO' in col.upper() or 'DESCRICAO' in col.upper() or 'TEXTO' in col.upper():
        coluna_texto = col
        break
if coluna_texto is None:
    for col in df.columns:
        if df[col].dtype == 'object':
            coluna_texto = col
            break
if coluna_texto is None:
    raise ValueError("Não foi possível identificar a coluna de texto")

# Preprocessar e vetorizar textos
X_teste = df[coluna_texto].fillna('').apply(preprocessar_texto)
X_teste_vectorized = vectorizer.transform(X_teste)

# Extrair features específicas para o teste
X_teste_features = pd.DataFrame([extrair_features_especificas(t) for t in X_teste])

# Combinar TF-IDF com features específicas
X_teste_combinado = hstack([X_teste_vectorized, X_teste_features.values])

# Fazer predições
probabilidades = modelo.predict_proba(X_teste_combinado)

# Aplicar threshold 0.3
threshold = 0.3
predicoes = (probabilidades[:, 1] >= threshold).astype(int)
df['PREDICAO'] = ['S' if p == 1 else 'N' for p in predicoes]

# Salvar resultados
timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
arquivo_saida = f'predicoes_teste_{timestamp}.xlsx'
df.to_excel(arquivo_saida, index=False)
print(f"\nPredições salvas em '{arquivo_saida}'")