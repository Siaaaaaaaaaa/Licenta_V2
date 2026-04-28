import os
import pandas as pd
import numpy as np 
import seaborn as sns
import matplotlib.pyplot as plt 
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_absolute_error, r2_score, classification_report, accuracy_score

base_path = os.path.dirname(__file__)
csv_read = os.path.join(base_path, 'student_stress.csv') 
data = pd.read_csv(csv_read)

# Standardizăm numele coloanelor ca să nu avem erori de scriere
data.columns = [c.strip().lower().replace(' ', '_') for c in data.columns]
output_file = open("date_licenta.txt", "w", encoding="utf-8") #scriem datele in fisier pt a fi mai usor de urmarit
output_file.write(f"Afișăm datele inițiale: \n {data.head()}\n\n")

output_dir = 'Grafice_Licenta'
if not os.path.exists(output_dir):
    os.makedirs(output_dir) #salvam graficele intr un folder ptr a fi mai usor de urmarit

# Analiza vizuală a datelor inițiale  
coloane_interes = ['study_hours', 'sleep_hours', 'social_media_usage', 'extracurricular_activities']

for col in coloane_interes:
    if col in data.columns:
        plt.figure(figsize=(8, 5))
        # Verificăm dacă e coloană numerică sau text pentru a alege graficul potrivit
        if data[col].dtype == 'object':
            sns.countplot(x=data[col], palette='viridis')
        else:
            sns.histplot(data[col], bins=15, kde=True, color='teal')
        
        plt.title(f'Analiza: {col.replace("_", " ").capitalize()}')
        plt.savefig(os.path.join(output_dir, f'analiza_{col}.png'))
        plt.close()

# Matricea de corelație (doar numeric)
plt.figure(figsize=(10, 8))
numeric_data = data.select_dtypes(include=[np.number])
sns.heatmap(numeric_data.corr(), annot=True, cmap='YlGnBu', fmt='.2f')
plt.title('Corelația Factorilor de Stres')
plt.savefig(os.path.join(output_dir, 'corelatie_factori.png'))
plt.close()

plt.figure(figsize=(10, 6))
sns.regplot(x='sleep_hours', y='exam_score', data=data, 
            scatter_kws={'alpha':0.5, 'color':'teal'}, 
            line_kws={'color':'red', 'label':'Linia de regresie'})

plt.title('Corelația Orelor de Somn cu Performanța')
plt.xlabel('Ore de Somn')
plt.ylabel('Scor Examen')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig(os.path.join(output_dir, 'justificare_regresie_somn.png'))
plt.close()

# Regresie pentru Exam Score 
data_ml = data.copy()

# Label encoding    
stres_map = {'Low': 1, 'Medium': 2, 'High': 3}
if 'stress_level' in data_ml.columns and data_ml['stress_level'].dtype == 'object':
    data_ml['stress_level'] = data_ml['stress_level'].map(stres_map)

# Encoding pentru restul coloanelor text
categorical_cols = data_ml.select_dtypes(include=['object']).columns.tolist()
data_ml = pd.get_dummies(data_ml, columns=categorical_cols, drop_first=True)

X = data_ml.drop(['exam_score','id'], axis=1)
y = data_ml['exam_score']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Antrenare Model Regresie (Random Forest)
model_reg = RandomForestRegressor(n_estimators=100, random_state=42)
model_reg.fit(X_train, y_train)
y_pred = model_reg.predict(X_test)

# Evaluare Regresie
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

output_file.write("Rezultate regresie: \n")
output_file.write(f"Scor R2: {r2:.3f}\n")
output_file.write(f"Eroare medie: {mae:.3f} puncte\n\n")

# Clasificare 
def transforma_in_clasa(scor):
    if scor < 60: return "Low Performance"
    elif scor < 80: return "Medium Performance"
    else: return "High Performance"

y_clasa_prezisa = [transforma_in_clasa(s) for s in y_pred]
y_clasa_reala = [transforma_in_clasa(s) for s in y_test]

output_file.write(" Clasificare bazată pe regresie\n")
acc = accuracy_score(y_clasa_reala, y_clasa_prezisa)
output_file.write(f"Acuratețe categorisire performanță: {acc:.3f}\n\n")
output_file.write("Raport detaliat:\n")
output_file.write(classification_report(y_clasa_reala, y_clasa_prezisa))

output_file.close()
print(f"Proces finalizat! Rezultatele sunt în 'date_licenta.txt' și graficele în '{output_dir}'.")