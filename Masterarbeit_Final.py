#!/usr/bin/env python
# coding: utf-8

# # Python-Code für Masterarbeit: 
# ## "Optimierung der Absatzprognose: Ein Machine Learning Ansatz"
# ## Anhang A

# In[ ]:


"""
Skript: Masterarbeit_Final-Copy1.py
Autor:  Philipp Reiwer
Datum:  2025-07-31

Environment:
  Python       : 3.9.13
  NumPy        : 1.24.4
  pandas       : 1.4.4
  scikit-learn : 1.0.2
  Matplotlib   : 3.5.2

Hardware:
  CPU : Intel64 Family 6 Model 142 Stepping 12, GenuineIntel
  Cores: 4 physisch, 8 logisch
  RAM : 15.8 GB
"""


# In[ ]:


# Bitte Pfad anpassen !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
output_dir = r'C:/Users/phili/OneDrive/Dokumente/VAWI/02_Kuse akt. Semester/Masterarbeit/Ergebnisdateien'
os.makedirs(output_dir, exist_ok=True)


# In[2]:


#gängige Imports
import pandas as pd
import numpy as np
import os
import seaborn as sns
import time
import joblib
from tqdm import tqdm
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.model_selection import ParameterGrid
# Stabilität des Notebooks erhöhen
np.random.seed(42)
# Um schöne Grafiken zu erstellen
get_ipython().run_line_magic('matplotlib', 'inline')
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import matplotlib.ticker as mtick 
mpl.rc('axes', labelsize=14)
mpl.rc('xtick', labelsize=12)
mpl.rc('ytick', labelsize=12)

# Schriftfamilie auf Arial setzen
plt.rcParams.update({
    'font.family':      'sans-serif',
    'font.sans-serif':  ['Arial'],
    'font.size':        12,
    'axes.titlesize':   16,
    'axes.labelsize':   14,
    'xtick.labelsize':  10,
    'ytick.labelsize':  10,
    'legend.fontsize':  10,
})


# # 1. Daten Import und Vorbereitung

# ## 1.1 Einlesen des Datensatzes

# In[3]:


# Einlesen des Datasets "train.csv" 
sales_data = pd.read_csv('C:/Users/phili/OneDrive/Dokumente/VAWI/02_Kuse akt. Semester/Masterarbeit/Rossmann Datensatz/rossmann-store-sales/train.csv', sep=',')
# Anzahl Zeilen und Spalten anzeigen
print(sales_data.shape)


# In[4]:


# Einlesen des Datasets "store.csv"
store_data = pd.read_csv('C:/Users/phili/OneDrive/Dokumente/VAWI/02_Kuse akt. Semester/Masterarbeit/Rossmann Datensatz/rossmann-store-sales/store.csv', sep=',')
# Anzahl Zeilen und Spalten anzeigen
print(store_data.shape)


# ## 1.2 Datensätze "sales.csv" und "store.csv" zusammenführen

# In[5]:


final_data = pd.merge(sales_data, store_data, on='Store', how='left')
# Anzahl Zeilen und Spalten anzeigen
print(final_data.shape)
# Ersten fünf Zeilen mit Spaltenüberschriften anzeigen
final_data.head()


# # 2. Datenverständnis

# ## 2.1 Aggregierter Tagesumsatz über den Zeitraum

# In[6]:


import matplotlib.pyplot as plt
import matplotlib.ticker as mtick 
import pandas as pd
import os
# Aggregation des Gesamtumsatzes
final_data['total_sales'] = final_data.groupby('Date')['Sales'].transform('sum')
# Plot des Gesamtumsatzes
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(final_data['Date'], final_data['total_sales'])
ax.set_title('Aggregierter Tagesumsatz über den Zeitraum')
ax.set_xlabel('Datum')
ax.set_ylabel('Aggregierter Tagesumsatz')
# Y-Achse in Millionen umwandeln
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'{x*1e-6:.1f} Mio.'))
# Zielverzeichnis erstellen, falls nicht vorhanden
output = r'C:/Users/phili/OneDrive/Dokumente/VAWI/02_Kuse akt. Semester/Masterarbeit/Grafiken'
os.makedirs(output, exist_ok=True)
# Grafik speichern
output_path = os.path.join(output, 'Aggregierter Tagesumsatz.png')
fig.savefig(output_path, format='png', dpi=300, bbox_inches='tight')
# Plot anzeigen
plt.show()


# ### 2.1.1 Deskriptive Statistikwerte des aggregierten Tagesumsatz

# In[7]:


final_data['total_sales'].describe().round(2)


# ## 2.2 Boxplot der Variable "Sales"

# In[8]:


# Boxplot Sales erstellen
fig, ax = plt.subplots(figsize=(8, 6))
sns.boxplot(
    y=final_data['Sales'],
    ax=ax,
    color='skyblue',
    linewidth=2,
    boxprops=dict(edgecolor='black', linewidth=2),
    whiskerprops=dict(color='black', linewidth=2),
    capprops=dict(color='black', linewidth=2),
    medianprops=dict(color='black', linewidth=2),
    flierprops=dict(markeredgecolor='black', markerfacecolor='none')
)
ax.set_title('Boxplot der Variable: Sales')
ax.set_ylabel('Tagesumsatz')
plt.tight_layout()
# Speicherung der Grafik im Zielverzeichnis 
output = r'C:/Users/phili/OneDrive/Dokumente/VAWI/02_Kuse akt. Semester/Masterarbeit/Grafiken'
os.makedirs(output, exist_ok=True)
# Grafik im Dateiformat PNG speichern
output_path = os.path.join(output, 'Boxplot_Sales.png')
fig.savefig(output_path, format='png', dpi=900, bbox_inches='tight')
# Plot anzeigen
plt.show()


# ### 2.2.1 Statistiken Boxplot "Sales"

# In[9]:


from matplotlib.cbook import boxplot_stats
# Boxplot-Statistiken berechnen
stats = boxplot_stats(final_data['Sales'], whis=1.5)[0]
# Ausgabe
print(f"Quartil 1 25% = {stats['q1']}")
print(f"Median        = {stats['med']}")
print(f"Quarti 3 75%  = {stats['q3']}")
print(f"Whisker Low   = {stats['whislo']}   (unteres Whisker-Ende)")
print(f"Whisker High  = {stats['whishi']}   (oberes Whisker-Ende)")
print(f"Ausreißer     = {stats['fliers']}   (Ausreißer)")


# ### 2.2.2 Anzahl der Ausreißer der Variable "Sales" berechnen

# In[10]:


# Interquartilsabstand für "Sales"
Q1_Sales = final_data['Sales'].quantile(0.25)
Q3_Sales = final_data['Sales'].quantile(0.75)
IQR_Sales = Q3_Sales - Q1_Sales
# Ausreißer definieren
Sales_outliers = final_data[(final_data['Sales'] < Q1_Sales - 1.5 * IQR_Sales) | 
                     (final_data['Sales'] > Q3_Sales + 1.5 * IQR_Sales)]
# Anzahl der Ausreißer
num_outliers = len(Sales_outliers)
# Gesamtzahl der Instanzen
total_instances = len(final_data)
# Prozentualer Anteil
pct_outliers = num_outliers / total_instances * 100
print(f"Anzahl der Ausreißer in Sales (IQR): {num_outliers}")
print(f"Anteil der Ausreißer: {pct_outliers:.2f}%")


# ## 2.3 Boxplot der Variable "Customers"

# In[11]:


# Plot erstellen
fig, ax = plt.subplots(figsize=(8, 6))        # Definition Zeichenfläche und Achse
sns.boxplot(y=final_data['Customers'],   # Boxplot erstellen aus Variable
   color='skyblue',                                # Farbe der Boxfläche
   boxprops=dict(edgecolor='black', linewidth=2),  # Rand der Box schwarz 2pt dick
   whiskerprops=dict(color='black', linewidth=2),  # Antennen
   capprops=dict(color='black', linewidth=2),      # Balken an den Enden
   medianprops=dict(color='black', linewidth=2),   # Medianlinie
   flierprops=dict(markeredgecolor='black',
                   markerfacecolor='none') # Ausreißerpunkte Füllung transparent
)           
ax.set_title('Boxplot der Variable: Customers') # Titelbeschriftung
ax.set_ylabel('Kundenanzahl zu einem Datum') # Achsenbeschriftung
plt.tight_layout() # Minimierung überschüssige Ränder
# Speicherung der Grafik im Zielverzeichnis 
output = r'C:/Users/phili/OneDrive/Dokumente/VAWI/02_Kuse akt. Semester/Masterarbeit/Grafiken'
os.makedirs(output, exist_ok=True)
# Grafik im Dateiformat PNG speichern
output_path = os.path.join(output, 'Boxplot_Customers.png')
fig.savefig(output_path, format='png', dpi=900, bbox_inches='tight')
# Plot anzeigen
plt.show()


# ### 2.3.1 Anzahl der Ausreißer der Variable "Customers" berechnen

# In[12]:


# Interquartilsabstand für "Customers"
Q1_Customers = final_data['Customers'].quantile(0.25)
Q3_Customers = final_data['Customers'].quantile(0.75)
IQR_Customers = Q3_Customers - Q1_Customers
# Ausreißer definieren
Customers_outliers = final_data[(final_data['Customers'] < Q1_Customers - 1.5 * IQR_Customers) | 
                     (final_data['Customers'] > Q3_Customers + 1.5 * IQR_Customers)]
# Anzahl der Ausreißer
num_outliers2 = len(Customers_outliers)
# Gesamtzahl der Instanzen
total_instances = len(final_data)
# Prozentualer Anteil
pct_outliers2 = num_outliers2 / total_instances * 100
print(f"Anzahl der Ausreißer in Customers (IQR): {num_outliers2}")
print(f"Anteil der Ausreißer: {pct_outliers2:.2f}%")


# ## 2.4 Verteilung der Ausreißer mit und ohne Promotion

# ### 2.4.1 Zählen der Ausreißer mit und ohne Promotion

# In[13]:


# Zählen der Ausreißer mit und ohne Promotion
outliers_with_promo = final_data[final_data['Sales'].isin(Sales_outliers['Sales'])]
# Gruppieren nach 'Promo' und Zählen der Ausreißer
outliers_count_by_promo = outliers_with_promo.groupby('Promo').size()
# Ausgabe der Ergebnisse
print(outliers_count_by_promo)


# ### 2.4.2 Grafik der Ausreißer mit und ohne Promotion

# In[14]:


import os
import matplotlib.pyplot as plt
# Tortendiagramm erstellen
fig, ax = plt.subplots(figsize=(8, 6))
outliers_count_by_promo.plot(
    kind='pie',
    autopct='%1.1f%%',
    startangle=90,
    colors=['lightgrey', 'lightblue'],
    ax=ax
)
ax.set_title('Verteilung der Ausreißer mit und ohne Promotion')
ax.set_ylabel('')  # Entfernt die y-Achsenbezeichnung
plt.tight_layout()
# Zielverzeichnis definieren
output = r'C:/Users/phili/OneDrive/Dokumente/VAWI/02_Kuse akt. Semester/Masterarbeit/Grafiken'
os.makedirs(output, exist_ok=True)
# Speicherpfad und Dateiname
output_path = os.path.join(output, 'Tortendiagramm_Ausreisser_Promotion.png')
# Grafik speichern
fig.savefig(output_path, format='png', dpi=900, bbox_inches='tight')
# Plot anzeigen
plt.show()


# ## 2.5 Boxplot der Variable "CompetitionDistance"

# In[15]:


# Plot erstellen
fig, ax = plt.subplots(figsize=(8, 6))        # Definition Zeichenfläche und Achse
sns.boxplot(y=final_data['CompetitionDistance'],   # Boxplot erstellen aus Variable
   color='skyblue',                                # Farbe der Boxfläche
   boxprops=dict(edgecolor='black', linewidth=2),  # Rand der Box schwarz 2pt dick
   whiskerprops=dict(color='black', linewidth=2),  # Antennen
   capprops=dict(color='black', linewidth=2),      # Balken an den Enden
   medianprops=dict(color='black', linewidth=2),   # Medianlinie
   flierprops=dict(markeredgecolor='black',
                   markerfacecolor='none') # Ausreißerpunkte Füllung transparent
)           
ax.set_title('Boxplot der Variable: CompetitionDistance') # Titelbeschriftung
ax.set_ylabel('Abstand zum Wettbewerb in Metern') # Achsenbeschriftung
plt.tight_layout() #Minimierung überschüssige Ränder
# Speicherung der Grafik im Zielverzeichnis 
output = r'C:/Users/phili/OneDrive/Dokumente/VAWI/02_Kuse akt. Semester/Masterarbeit/Grafiken'
os.makedirs(output, exist_ok=True)
# Grafik im Dateiformat PNG speichern
output_path = os.path.join(output, 'Boxplot_CompetitionDistance.png')
fig.savefig(output_path, format='png', dpi=900, bbox_inches='tight')
# Plot anzeigen
plt.show()


# ### 2.5.1 Anzahl der Ausreißer der Variable "CompetitionDistance" berechnen

# In[16]:


# Interquartilsabstand für 
Q1_CompetitionDistance = final_data['CompetitionDistance'].quantile(0.25)
Q3_CompetitionDistance = final_data['CompetitionDistance'].quantile(0.75)
IQR_CompetitionDistance = Q3_CompetitionDistance - Q1_CompetitionDistance
# Ausreißer definieren
CompetitionDistance_outliers = final_data[(final_data['CompetitionDistance'] < Q1_CompetitionDistance - 1.5 * IQR_CompetitionDistance) | 
                     (final_data['CompetitionDistance'] > Q3_CompetitionDistance + 1.5 * IQR_CompetitionDistance)]
# Anzahl der Ausreißer
num_outliers3 = len(CompetitionDistance_outliers)
# Gesamtzahl der Instanzen
total_instances = len(final_data)
# Prozentualer Anteil
pct_outliers3 = num_outliers3 / total_instances * 100
print(f'Anzahl der Ausreißer in CompetitionDistance (IQR): {len(CompetitionDistance_outliers)}')
print(f"Anteil der Ausreißer: {pct_outliers3:.2f}%")


# ## 2.6 Streudiagramm der Variablen „Sales“ und „CompetitionDistance“ 

# In[17]:


# Zeichenfläche und Achsen definieren
fig, ax = plt.subplots(figsize=(8, 6))
# Streudiagramm erstellen
sns.scatterplot(
    x=final_data['CompetitionDistance'],
    y=final_data['Sales'],
    edgecolor='black',   # Randfarbe der Punkte
    facecolor='skyblue', # Füllfarbe
    s=20,                # Punktgröße
    alpha=0.6,           # Transparenz für bessere Lesbarkeit
    ax=ax
)
# Achsen und Titel beschriften
ax.set_title('Streudiagramm: Sales vs. CompetitionDistance')
ax.set_xlabel('Abstand zum Wettbewerb in Metern')
ax.set_ylabel('Umsatz in €')
plt.tight_layout()
# Zielverzeichnis definieren und erstellen, falls nicht vorhanden
output = r'C:/Users/phili/OneDrive/Dokumente/VAWI/02_Kuse akt. Semester/Masterarbeit/Grafiken'
os.makedirs(output, exist_ok=True)
# Pfad und Speichern der Grafik als PNG
output_path = os.path.join(output, 'Streudiagramm_Sales_vs_CompetitionDistance.png')
fig.savefig(output_path, format='png', dpi=900, bbox_inches='tight')
# Plot anzeigen
plt.show()


# ## 2.7 Wärmebilddiagramm zwischen „Sales“ und relevanten Variablen 

# In[18]:


# Korrelation berechnen
correlation_matrix = final_data[['Sales', 'Promo', 'Customers', 'DayOfWeek', 'CompetitionDistance']].corr(method='pearson')
# Plot-Größe und Figure definieren
fig, ax = plt.subplots(figsize=(8, 6))
# Heatmap erstellen
sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    vmin=-1,
    vmax=1,
    ax=ax
)
# Titel setzen
ax.set_title('Korrelation zwischen Sales und anderen Variablen')
# Speicherpfad definieren
output = r'C:/Users/phili/OneDrive/Dokumente/VAWI/02_Kuse akt. Semester/Masterarbeit/Grafiken'
os.makedirs(output, exist_ok=True)
output_path = os.path.join(output, 'Heatmap_Korrelation_Sales.png')
# Grafik speichern
fig.savefig(output_path, format='png', dpi=900, bbox_inches='tight')
# Grafik anzeigen
plt.show()


# ## 2.8 Wärmebilddiagramm durchschnittlicher Umsätze nach Wochentag und Monat 

# In[19]:


final_data['Date'] = pd.to_datetime(final_data['Date'])
# Monat als Format YYYY-MM extrahieren
final_data['Month'] = final_data['Date'].dt.to_period('M').astype(str)
# Wochentag extrahieren (Montag=1, Sonntag=7)
final_data['Weekday'] = final_data['Date'].dt.weekday + 1
# Pivot-Tabelle erstellen
pivot = final_data.pivot_table(values='Sales', index='Weekday', columns='Month', aggfunc='mean')
# Plot-Größe und Figure definieren
fig, ax = plt.subplots(figsize=(10, 6))
# Heatmap zeichnen
sns.heatmap(
    pivot,
    cmap='YlGnBu',
    annot=False,
    fmt='.0f',
    cbar_kws={'label': 'Durchschnittlicher Umsatz'},
    ax=ax
)
# Titel und Achsenbeschriftung setzen
ax.set_title('Durchschnittlicher Umsatz nach Wochentag und Monat')
ax.set_xlabel('Monat')
ax.set_ylabel('Wochentag')
# Speicherpfad definieren
output = r'C:/Users/phili/OneDrive/Dokumente/VAWI/02_Kuse akt. Semester/Masterarbeit/Grafiken'
os.makedirs(output, exist_ok=True)
output_path = os.path.join(output, 'Heatmap_Umsatz_Wochentag_Monat.png')
# Grafik speichern
fig.savefig(output_path, format='png', dpi=900, bbox_inches='tight')
# Grafik anzeigen
plt.show()
# temporäre Spalte wieder entfernen, falls nötig
if 'Month' in final_data.columns:
    del final_data['Month']
if 'Weekday' in final_data.columns:
    del final_data['Weekday']


# # 3. Datenvorbereitung

# ## 3.1 Minimal- und Maximalwerte kappen in Variabel "CompetitionDistance"

# In[20]:


# Kappungsgrenzen berechnen
lower_bound = Q1_CompetitionDistance - 1.5 * IQR_CompetitionDistance
upper_bound = Q3_CompetitionDistance + 1.5 * IQR_CompetitionDistance
# Kappen mit clip(), direkt in der Variable
final_data['CompetitionDistance'] = final_data['CompetitionDistance'].clip(lower=lower_bound, upper=upper_bound)


# ## 3.2 Boxplot der Variable "CompetitionDistance" nach Kappung

# In[21]:


# Plot erstellen
fig, ax = plt.subplots(figsize=(8, 6))        # Definition Zeichenfläche und Achse
sns.boxplot(y=final_data['CompetitionDistance'],   # Boxplot erstellen aus Variable
   color='skyblue',                                # Farbe der Boxfläche
   boxprops=dict(edgecolor='black', linewidth=2),  # Rand der Box schwarz 2pt dick
   whiskerprops=dict(color='black', linewidth=2),  # Antennen
   capprops=dict(color='black', linewidth=2),      # Balken an den Enden
   medianprops=dict(color='black', linewidth=2),   # Medianlinie
   flierprops=dict(markeredgecolor='black',
                   markerfacecolor='none') # Ausreißerpunkte Füllung transparent
)           
ax.set_title('Boxplot der Variable: CompetitionDistance nach Kappung') # Titelbeschriftung
ax.set_ylabel('Abstand zum Wettbewerb in Metern') # Achsenbeschriftung
plt.tight_layout() #Minimierung überschüssige Ränder
# Speicherung der Grafik im Zielverzeichnis 
output = r'C:/Users/phili/OneDrive/Dokumente/VAWI/02_Kuse akt. Semester/Masterarbeit/Grafiken'
os.makedirs(output, exist_ok=True)
# Grafik im Dateiformat PNG speichern
output_path = os.path.join(output, 'Boxplot_CompetitionDistance nach Kappung.png')
fig.savefig(output_path, format='png', dpi=900, bbox_inches='tight')
# Plot anzeigen
plt.show()


# ## 3.3 Fehlende Werte pro Variable im vorliegenden Datensatz 

# In[22]:


# fehlende Werte anzeigen
final_data.isnull().sum()


# ### 3.3.1 fehlende Werte ersetzen Spalte "Competition Distance"

# In[23]:


# Einsetzen der Methode "fillna", um fehlende Werte in der Spalte durch den Median der übrigen Werte zu ersetzen
# Einsatz von Median und nicht Mittelwert, da der Median unempfindlicher gegen Ausreißer ist
final_data['CompetitionDistance'].fillna(final_data['CompetitionDistance'].median(), inplace=True)


# ## 3.4 fehlende Werte ersetzen Spalten "CompetitionOpenSinceMonth" & "CompetitionOpenSinceYear"

# In[24]:


final_data['CompetitionOpenSinceMonth'].fillna(0, inplace=True)
final_data['CompetitionOpenSinceYear'].fillna(0, inplace=True)


# ### 3.4.1 "CompetitionOpenSinceMonth" & "CompetitionOpenSinceYear" zusammenführen zu neuer Variable mit Datumsformat

# In[25]:


# Daten filtern: Zeilen mit 0 in beiden Spalten nicht anzeigen
no_zero = (final_data['CompetitionOpenSinceYear'] != 0) & (final_data['CompetitionOpenSinceMonth'] != 0)
# 'day'-Spalte hinzufügen mit 1 als Tag definieren (nur für gefilterte Zeilen)
final_data.loc[no_zero, 'day'] = 1
# Datumsumwandlung: temporärer Datensatz mit umbenannten Spalten für Erstellung der Datumsspalte
temp = final_data.loc[no_zero, ['CompetitionOpenSinceYear', 'CompetitionOpenSinceMonth', 'day']].rename(
    columns={'CompetitionOpenSinceYear': 'year', 'CompetitionOpenSinceMonth': 'month'}
)
# Datumsspalte (Datum im Fomar YYYY-MM_DD nur für gefilterte Zeilen erstellen)
final_data.loc[no_zero, 'CompetitionOpenSinceDate'] = pd.to_datetime(temp)
# 'day'-Spalte entfernen, wenn nicht mehr benötigt
final_data.drop(columns=['day'], inplace=True)


# ### 3.4.2 Zusätzliche Variable erstellen die angibt, ob Werte für"CompetitionOpenSinceMonth" & "CompetitionOpenSinceYear" vorhanden sind

# In[26]:


# Erstellung einer neuen Spalte mit dem Namen "CompetitionOpenAvailable" "(1 wenn Datum verfügbar; 0 wenn kein Datum vorhanden)
final_data['CompetitionOpenAvailable'] = final_data['CompetitionOpenSinceDate'].notna().astype(int)
# Kontrolle
print(final_data[['CompetitionOpenSinceDate', 'CompetitionOpenAvailable']].head())


# ### 3.4.3 Füllen der NaT-Werte in der Variable "CompetitionOpenSinceDate" mit einem Dummy-Wert    

# In[27]:


# Fehlende Werte werden durch den 01.01.1800 ersetzt:
dummy_date = pd.to_datetime("1800-01-01")
final_data['CompetitionOpenSinceDate'] = final_data['CompetitionOpenSinceDate'].fillna(dummy_date)


# ## 3.5 Fehlende Werte in den Spalten 'Promo2SinceWeek', 'Promo2SinceYear' & PromoInterval

# In[28]:


# Auszug der Daten anzeigen
print(final_data[['Promo2', 'Promo2SinceWeek','Promo2SinceYear','PromoInterval']].sample(500))


# ### 3.5.1 fehlende Werte ersetzen in Spalten 'Promo2SinceWeek', 'Promo2SinceYear' & 'PromoInterval'

# In[29]:


final_data['Promo2SinceWeek'].fillna(0, inplace=True)
final_data['Promo2SinceYear'].fillna(0, inplace=True)
final_data['PromoInterval'].fillna(0, inplace=True)


# ### 3.5.2 'Promo2SinceWeek' & 'Promo2SinceYear' zusammenführen zu neuer Variable mit Datumsformat

# In[30]:


# Daten filtern: Zeilen mit 0 in beiden Spalten
no_zero_promo = (final_data['Promo2SinceYear'] != 0) & (final_data['Promo2SinceWeek'] != 0)
# 'day'-Spalte hinzufügen mit 1 als Tag definieren (nur für gefilterte Zeilen)
final_data.loc[no_zero_promo, 'day'] = 1
# Datumsumwandlung: temporärer Datensatz mit umbenannten Spalten für Erstellung der Datumsspalte
temp2 = final_data.loc[no_zero_promo, ['Promo2SinceYear', 'Promo2SinceWeek', 'day']].rename(
    columns={'Promo2SinceYear': 'year', 'Promo2SinceWeek': 'week'}
)
# Erstellen Datum-Strings im ISO-Wochenformat: "YYYY-Www-d"
temp2['date_string'] = temp2['year'].astype(int).astype(str) + '-W' +     temp2['week'].astype(int).astype(str).str.zfill(2) + '-' +     temp2['day'].astype(int).astype(str)
# Konvertiere den Datum-String in ein Datumsformat.
final_data.loc[no_zero_promo, 'Promo2SinceDate'] = pd.to_datetime(temp2['date_string'], format="%G-W%V-%u")
# 'day'-Spalte entfernen, da nicht mehr benötigt
final_data.drop(columns=['day'], inplace=True)


# ### 3.5.3 Füllen der NaT-Werte in der Variable "Promo2SinceDate" mit einem Dummy-Wert    

# In[31]:


# Fehlende Werte werden durch den 01.01.1800 ersetzt:
dummy_date = pd.to_datetime("1800-01-01")
final_data['Promo2SinceDate'] = final_data['Promo2SinceDate'].fillna(dummy_date)


# ## 3.6 Transformieren der Spalten 'PromoInterval', 'Store Type, 'Assortment' in kategorische Werte in neuen Spalten

# ### 3.6.1 Anzahl der Datenausprägung anzeigen von "PromoInterval"

# In[32]:


# Anzahl der Datenausprägung anzeigen von PromoInterval
counts = final_data['PromoInterval'].value_counts()
print(counts)


# ### 3.6.2 One-Hot Encoding "PromoInterval"

# In[33]:


# Spalte 'PromoInterval' in kategorische Spalte umwandeln
final_data['Promo2Interval_cat'] = final_data['PromoInterval'].astype('category')
# One-Hot-Encoding durchführen, Spalten erstellen und an den Datensatz anhängen
promo2_spalten = pd.get_dummies(final_data['Promo2Interval_cat'], prefix='Promo2')
final_data = pd.concat([final_data, promo2_spalten], axis=1)


# ### 3.6.3 Anzahl der Datenausprägung anzeigen von "StoreType"

# In[34]:


# Anzahl der Datenausprägung anzeigen von Store Type
counts6 = final_data['StoreType'].value_counts()
print(counts6)


# ### 3.6.4 One-Hot Encoding "StoreType"

# In[35]:


# Spalte 'StoreType' in kategorische Spalte umwandeln
final_data['StoreType_cat'] = final_data['StoreType'].astype('category')
# One-Hot-Encoding durchführen und Spalten erstellen und an den Basisdatensatz anhängen
StoreType_spalten = pd.get_dummies(final_data['StoreType_cat'], prefix='StoreType')
final_data = pd.concat([final_data, StoreType_spalten], axis=1)


# ### 3.6.5 Anzahl der Datenausprägung anzeigen von "Assortment"

# In[36]:


# Anzahl der Datenausprägung anzeigen von Store Type
counts6 = final_data['Assortment'].value_counts()
print(counts6)


# ### 3.6.6 One-Hot Encoding "Assortment"

# In[37]:


# Spalte 'Assortment' in kategorische Spalte umwandeln
final_data['Assortment_cat'] = final_data['Assortment'].astype('category')
# One-Hot-Encoding durchführen und Spalten erstellen und an den Basisdatensatz anhängen
Assortment_spalten = pd.get_dummies(final_data['Assortment_cat'], prefix='Assortment')
final_data = pd.concat([final_data, Assortment_spalten], axis=1)


# ## 3.7 Überprüfen der Datentypen

# In[38]:


# Prüfung der Datentypen der Spalten vom Datensatz final_data
print(final_data.dtypes)


# In[39]:


# Aggregation des Gesamtumsatzes
final_data['total_sales'] = final_data.groupby('Date')['Sales'].transform('sum')
# Plot des Gesamtumsatzes
fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(final_data['Date'], final_data['total_sales'])
ax.set_title('Aggregierter Tagesumsatz über den Zeitraum')
ax.set_xlabel('Datum')
ax.set_ylabel('Aggregierter Tagesumsatz')
# Y-Achse in Millionen umwandeln
ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda x, _: f'{x*1e-6:.1f} Mio.'))
# Zielverzeichnis erstellen, falls nicht vorhanden
output = r'C:/Users/phili/OneDrive/Dokumente/VAWI/02_Kuse akt. Semester/Masterarbeit/Grafiken'
os.makedirs(output, exist_ok=True)
# Grafik speichern
output_path = os.path.join(output, 'Aggregierter Tagesumsatz_final.png')
fig.savefig(output_path, format='png', dpi=900, bbox_inches='tight')
# Plot anzeigen
plt.show()


# ### 3.7.1 Überprüfen der Datentypen Spalte: 'Date'

# In[40]:


# Transformieren der Spalte 'Date' in Datumsformat
final_data['Date'] = pd.to_datetime(final_data['Date'], errors='coerce')


# In[41]:


# Check Format Spalte 'Date'
print(final_data['Date'].dtype)


# ### 3.7.2 Überprüfen der Datentypen Spalte: 'StateHoliday'

# In[42]:


# Anzahl der Datenausprägung anzeigen von StateHoliday
counts4 = final_data['StateHoliday'].value_counts()
print(counts4)


# In[43]:


# Ersetze String-"0" durch Integer 0
final_data['StateHoliday'] = final_data['StateHoliday'].replace("0", 0)


# In[44]:


# Erneut Anzahl der Datenausprägung anzeigen von StateHoliday
counts5 = final_data['StateHoliday'].value_counts()
print(counts5)


# ## 3.8 One-Hot Encoding "StateHoliday"

# In[45]:


# Spalte 'StateHoliday' in kategorische Spalte umwandeln
final_data['StateHoliday_cat'] = final_data['StateHoliday'].astype('category')
# One-Hot-Encoding durchführen und Spalten erstellen und an den Basisdatensatz anhängen
StateHoliday_spalten = pd.get_dummies(final_data['StateHoliday_cat'], prefix='StateHoliday')
final_data = pd.concat([final_data, StateHoliday_spalten], axis=1)


# ## 3.9 Erstellung zeitverzögerte und gleitende Variablen 

# In[46]:


import pandas as pd # Import der Bibliothek Pandas
# Sortierung der Daten nach Filiale & Datum, zur korrekten Variablenerstel-lung
final_data = final_data.sort_values(by=['Store', 'Date'])
# Erstellung der zeitverzögerten Variable (Umsatz vor 7 Tagen)
final_data['Sales_zeitv_7'] = final_data.groupby('Store')['Sales'].shift(7)
# Erstellung der gleitenden Variable (Mittelwert der letzten 7 Tagen)
final_data['Sales_gleitMW_7'] = final_data.groupby('Store')['Sales'].shift(1).rolling(window=7).mean()


# ## 3.10 Spalten mit Datumsformat aufteilen in Spalten mit numerischen Werten 

# In[47]:


# Spalte im Datumsformat aufteilen in Spalten mit numerischen Werten
final_data['Year']  = final_data['Date'].dt.year
final_data['Month'] = final_data['Date'].dt.month
final_data['Day']   = final_data['Date'].dt.day
final_data['YearCOS']  = final_data['CompetitionOpenSinceDate'].dt.year
final_data['MonthCOS'] = final_data['CompetitionOpenSinceDate'].dt.month
final_data['DayCOS']   = final_data['CompetitionOpenSinceDate'].dt.day
final_data['YearPromo2']  = final_data['Promo2SinceDate'].dt.year
final_data['MonthPromo2'] = final_data['Promo2SinceDate'].dt.month
final_data['DayPromo2']   = final_data['Promo2SinceDate'].dt.day


# ## 3.11 Auswahl relevanter Variablen und Speicherung in neuer Datenbasis 

# In[48]:


# gelöschte Spalten: 'CompetitionOpenSinceMonth', 'CompetitionOpenSinceYear', 'Promo2SinceWeek', 'Promo2SinceYear' 'PromoInterval', 
#                     'Weekday', 'is_outlier', 'total_sales', 'StateHoliday', 'Assortment', 'StoreType', 'PromoInterval', 'Promo2Interval_cat',
#                      'StoreType_cat', 'Assortment_cat', 'StateHoliday_cat',
# Liste gewünschter Spalten
relevante_spalten = [
    'Store', 'DayOfWeek', 'Date', 'Year', 'Month', 'Day', 'Sales', 'Customers', 'Open', 'Promo', 'SchoolHoliday',
    'CompetitionDistance', 'Promo2', 'CompetitionOpenSinceDate', 'YearCOS', 'MonthCOS', 'DayCOS', 'CompetitionOpenAvailable',
    'Promo2SinceDate', 'YearPromo2', 'MonthPromo2', 'DayPromo2', 'Promo2_0', 'Promo2_Feb,May,Aug,Nov', 'Promo2_Jan,Apr,Jul,Oct',
    'Promo2_Mar,Jun,Sept,Dec', 'StoreType_a', 'StoreType_b', 'StoreType_c', 'StoreType_d',
    'Assortment_a', 'Assortment_b', 'Assortment_c', 'StateHoliday_0', 'StateHoliday_a',
    'StateHoliday_b', 'StateHoliday_c', 'Sales_zeitv_7', 'Sales_gleitMW_7' 
]
# Spalten auswählen und Kopie erstellen
base_data = final_data[relevante_spalten].copy()


# # 4. Modellierung

# ## 4.1 Datensplit: Training 70%, Validation 30%, Test letzte 30 Tage

# In[49]:


import pandas as pd # Import der Bibliothek Panda
# TEST-Zeitraum = letzter voller Monat im Datensatz
last_date = base_data['Date'].max()
test_start = pd.Timestamp(year=last_date.year, month=last_date.month, day=1)
test_end = last_date  
test_base_data = base_data[(base_data['Date'] >= test_start) & (base_data['Date'] <= test_end)].copy()
# TRAIN + VALIDIERUNG = alle Daten vor dem Testzeitraum
tv_base_data = base_data[base_data['Date'] < test_start].copy()
# Teilung für 70/30 innerhalb Train+Validierung
unique_months = tv_base_data['Date'].dt.to_period('M').drop_duplicates().sort_values()
cutoff_month = unique_months.iloc[int(len(unique_months) * 0.7)]
cutoff_date = cutoff_month.to_timestamp(how='end')  
# Split Train vs. Validation
train_base_data = tv_base_data[tv_base_data['Date'] <= cutoff_date].copy()
val_base_data = tv_base_data[tv_base_data['Date'] > cutoff_date].copy()
# Kontrolle der Aufteilung
print(f"Training:   {train_base_data['Date'].min().date()} – {train_base_data['Date'].max().date()} "
      f"({train_base_data['Date'].nunique()} Tage)")
print(f"Validation: {val_base_data['Date'].min().date()} – {val_base_data['Date'].max().date()} "
      f"({val_base_data['Date'].nunique()} Tage)")
print(f"Test:       {test_base_data['Date'].min().date()} – {test_base_data['Date'].max().date()} "
      f"({test_base_data['Date'].nunique()} Tage)")


# 
# 
# ## 4.2 ARIMA

# In[50]:


import pmdarima as pm
from joblib import Parallel, delayed
#........................................................................................................
# 0. Cache-Dateien
#........................................................................................................
cache_file = os.path.join(output_dir, 'arima_results_Final.pkl')
#........................................................................................................
# 1. Datenvorbereitung
#........................................................................................................
# Zufällige Auswahl gültiger Filialen (wurde verwendet in der Trainingsphase, um Rechenzeit zu begrenzen)
all_stores = train_base_data['Store'].unique()
valid = [s for s in all_stores if s in val_base_data['Store'].values and s in test_base_data['Store'].values]
np.random.seed(42)
store_ids = np.random.choice(valid, size=min(1115, len(valid)), replace=False) # all Filialen gewählt mit 1.115
# Einmaliges Vorsortieren in "Dicts" nach Datum (Anforderung von ARIMA) und Gruppierung der Stores
def make_series_dict(df):
    return {
        store: grp.set_index('Date')['Sales'].asfreq('D').fillna(0)
        for store, grp in df.groupby('Store') if store in store_ids
    }
# Vorsortierung und Gruppierung anwenden auf Trainings-, Validierungs- und Testdaten
train_ser = make_series_dict(train_base_data)
val_ser   = make_series_dict(val_base_data)
test_ser  = make_series_dict(test_base_data)
#........................................................................................................
# 2. Defintion für Gittersuche (in diesem Fall mit auto_arima)
#........................................................................................................
# Einzelnes Laden der Zeitreihen für jeweiligen Store, Prozess wird für alle Filialen durchlaufen wird 
def process_store(store_id):
    y_train = train_ser[store_id]
    y_val   = val_ser[store_id]
    y_test  = test_ser[store_id]
    if y_val.empty or y_test.empty:
        return None
# Definition des Modells mit auto_arima
    model = pm.auto_arima(
        y_train, #
        seasonal=True, m=7, # Angabe wöchentliche Saisonalität für (Seasonal)ARIMA
        D=1, max_D=1,
        start_p=0, max_p=2,
        start_q=0, max_q=2,
        start_P=0, max_P=2,
        start_Q=0, max_Q=2,
        stepwise=True, # Schrittweise, heuristische Suche zur Optimierung der Rechenzeit
        suppress_warnings=True, # Warnungen unterdrücken
        error_action='ignore' # Fortfahren bei Fehlern
    )
    # Erestellung der Forecasts für Validierungs- und Testdaten pro Store
    n_val, n_test = len(y_val), len(y_test)
    fc = np.nan_to_num(model.predict(n_periods=n_val + n_test), nan=0.0)
    pred_val  = pd.Series(fc[:n_val],  index=y_val.index)
    pred_test = pd.Series(fc[n_val:],  index=y_test.index)
# Berechnung und Speicherung der Prognosefehler
    rmse_v = np.sqrt(mean_squared_error(y_val, pred_val))
    mae_v  = mean_absolute_error(y_val, pred_val)
    rmse_t = np.sqrt(mean_squared_error(y_test, pred_test))
    mae_t  = mean_absolute_error(y_test, pred_test)
#Zusammenfassen der Ergebnisse
    return {
        "Store": store_id,
        "ARIMA_Order": model.order,
        "Seasonal_Order": model.seasonal_order,
        "RMSE_Val": rmse_v,
        "MAE_Val": mae_v,
        "RMSE_Test": rmse_t,
        "MAE_Test": mae_t,
        "Forecast_Test": pred_test
    }
#........................................................................................................
# 3. Durchführen der manauellen Gittersuche 
# 4. Finales Modelltraining
# 5. Prognose auf Testdaten
#........................................................................................................
if os.path.exists(cache_file): # Überprüfen ob Cache-Datei vorhanden
    raw_results = joblib.load(cache_file)
    print(f"ARIMA-Ergebnisse aus Cache geladen: {cache_file}")
else:
    print("Starte Zeitmessung für alle Phasen...")

    # Hyperparameteroptimierung + Modelltraining + Forecast in einem Schritt pro Store
    t_start = time.time() # Start der Zeitmessung
    raw_results = Parallel(n_jobs=-1)(# Alle CPU Kernel nutzen für Berechnungsoptimierung
        delayed(process_store)(store_id) for store_id in tqdm(store_ids, desc="ARIMA für Stores")
    )# Alle Filialen gleichzeitig ausführen
    t_end = time.time() # Ende der Zeitmessung

    raw_results = [r for r in raw_results if r] # Fehler ausschließen
    joblib.dump(raw_results, cache_file) # Ergebnisse speichern
    print(f"ARIMA-Ergebnisse berechnet und gespeichert: {cache_file}")
    print("\nZeitaufwand für alle 1115 Stores:")
    print(f"  1) Parametertuning + Training + Prognose: {t_end - t_start:.1f} Sekunden")
#........................................................................................................
# 6. Prognosefehler Validierungsdaten
# 7  Prognosefehler Testdaten
#........................................................................................................
# Datensatz aus den Ergebnissen erstellen
results_df = pd.DataFrame([
    {k: v for k, v in r.items() if k != "Forecast_Test"}
    for r in raw_results
]).sort_values("Store")
# Fehlermetriken berechnen und ausgeben
print("\nDurchschnitt über alle Stores:")
for metric in ["RMSE_Val", "MAE_Val", "RMSE_Test", "MAE_Test"]:
    print(f"  {metric:11s}: {results_df[metric].mean():.2f}")
#........................................................................................................
# 99. Datensatz erstellen für die Grafik
#........................................................................................................
fc_df = pd.concat(
    [r["Forecast_Test"].rename(r["Store"]) for r in raw_results],
    axis=1
).fillna(0)


# ### 4.2.1 Aggregierte Umsatzgrafik (Liniendiagramm)

# In[51]:


#........................................................................................................
# Ist‑Umsatz aus Test-Set aggregieren 
#........................................................................................................
actual_agg = (
    test_base_data
      .groupby('Date')['Sales']
      .sum()
      .sort_index()
)
#........................................................................................................
# Aggregierter Forecast
#........................................................................................................
forecast_agg = fc_df.sum(axis=1).sort_index()
#........................................................................................................
# Speichern der Grafik als PNG
#........................................................................................................
output_path = os.path.join(output_dir, 'Aggregierter_Umsatzverlauf_Ist_vs_Prognose.png')
#........................................................................................................
# Grafik erstellen
#........................................................................................................
fig, ax = plt.subplots(figsize=(12, 6))
# Linien definieren
ax.plot(actual_agg.index, actual_agg,
        label='Ist',
        color='black', linewidth=2)
ax.plot(forecast_agg.index, forecast_agg,
        label='Prognose',
        color='red', linewidth=4)
# Beschriftungen & Titel
ax.set_title('Aggregierter Umsatzverlauf: Ist vs. ARIMA Prognose (Testdaten)', pad=10) 
ax.set_xlabel('Datum')
ax.set_ylabel('Aggregierter Tagesumsatz in Mio €')  # Achsenbeschriftung anpassen
# Legende ohne Rahmen
ax.legend(frameon=False)
# Ränder definieren
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['left'].set_linewidth(1.5)
ax.tick_params(axis='both', which='major', length=5, width=1.5)
# Y‑Achse in Millionen formatieren
ax.yaxis.set_major_formatter(
    mtick.FuncFormatter(lambda x, pos: f'{x/1e6:,.1f}')
)
# Layout anpassen
plt.tight_layout()
# Grafik speichern
fig.savefig(output_path, format='png', dpi=900, bbox_inches='tight')
# Grafik anzeigen
plt.show()


# ## 4.3 Random Forest

# In[52]:


from sklearn.ensemble import RandomForestRegressor
#........................................................................................................
# 0. Cache-Dateien
#........................................................................................................
cache_params_file = os.path.join(output_dir, 'rf_best_params_xtension_Final.pkl')
cache_pred_file   = os.path.join(output_dir, 'rf_pred_test_xtension_Final.pkl')
#........................................................................................................
# 1. Datenvorbereitung
#........................................................................................................
# zusätzliche Datenbereinigung (Unendlichkeiten, fehlende Werte) betrifft nur 'Sales_zeitv_7','Sales_gleitMW_7'
for df in (train_base_data, val_base_data, test_base_data):
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
features = [# vollständig vorbereitete Variablen ersetzen
    'Store','DayOfWeek','Year','Month','Day','Customers','Open','Promo','SchoolHoliday',
    'CompetitionDistance','Promo2','YearCOS','MonthCOS','DayCOS','CompetitionOpenAvailable',
    'YearPromo2','MonthPromo2','DayPromo2','Promo2_0',
    'Promo2_Feb,May,Aug,Nov','Promo2_Jan,Apr,Jul,Oct','Promo2_Mar,Jun,Sept,Dec',
    'StoreType_a','StoreType_b','StoreType_c','StoreType_d',
    'Assortment_a','Assortment_b','Assortment_c',
    'StateHoliday_0','StateHoliday_a','StateHoliday_b','StateHoliday_c',
    'Sales_zeitv_7','Sales_gleitMW_7'
]
# Übergabe der Variablen/Zielvariablen an X/Y für Train, Val, Test in 
X_train, y_train = train_base_data[features].values, train_base_data['Sales'].values
X_val,   y_val   = val_base_data  [features].values, val_base_data  ['Sales'].values
X_test,  y_test  = test_base_data [features].values, test_base_data ['Sales'].values
#........................................................................................................
# 2. Defintion für Gittersuche
#........................................................................................................
param_grid = {
   'n_estimators':       [50, 100, 200, 300],
    'max_depth':         [None, 10, 15, 20],
    'min_samples_split': [5, 10],
    'min_samples_leaf':  [2, 5],
    'max_features':      ['sqrt', 'log2'],
    'max_samples':       [0.7, 0.8]
}
#........................................................................................................
# 3. Durchführen der manauellen Gittersuche 
#........................................................................................................
if os.path.exists(cache_params_file):# Überprüfen ob Cache-Datei vorhanden
    best_params = joblib.load(cache_params_file)
    print(f"Geladene Hyperparameter aus Cache: {best_params}")
else: # Durchführung der manuellen Gittersuche
    best_score = np.inf
    best_params = None
    print("Starte Grid Search auf Validierungsdaten …")

    t_grid_start = time.time() # Start der Zeitmesseung
    for params in tqdm(list(ParameterGrid(param_grid)), desc="Param-Kombis"): # Schleife für alle HP-Kombi's
        rf = RandomForestRegressor(
            **params, # HP für Gittersuche
            oob_score=False, # kein OOB Score in Gittersuche
            n_jobs=-1, #nutzt alle CPU-Kernel für kürzere Berechnungszeit
            random_state=42 # für repräsentative Ergebnisse, zufällig für Bootstrap
        )
        rf.fit(X_train, y_train) # modelliertes RF-Modell Trainieren mit jeweiliger HP-Kombi
        pred_val = rf.predict(X_val) # Vorhersage der Validierungsdaten
        rmse = np.sqrt(mean_squared_error(y_val, pred_val)) # Berechnung RMSE
        if rmse < best_score: # Abgleich und Speicherung der besten HP-Kombi
            best_score = rmse
            best_params = params
    t_grid_end = time.time() # Ende der Zeitmessung
    joblib.dump(best_params, cache_params_file) # Speicherung der besten HP-Kombi
    print(f"Beste Hyperparameter (Val RMSE={best_score:.2f}) gespeichert: {best_params}")
    print(f"Grid Search Dauer: {t_grid_end - t_grid_start:.1f}s")
#........................................................................................................
# 4. Finales Modelltraining
#........................................................................................................
rf_final = RandomForestRegressor(# Finales Modell mit den besten HP aus der manuellen Gittersuche
    **best_params,
    oob_score=True,
    n_jobs=-1,
    random_state=42
)
t_train_start = time.time()
rf_final.fit(X_train, y_train) # finales Modelltraining
t_train_end = time.time()
print(f"\nTrainingszeit (final): {t_train_end - t_train_start:.1f}s")
print(f"OOB-R² (final): {rf_final.oob_score_:.4f}")
#........................................................................................................
# 5. Prognose auf Testdaten
#........................................................................................................
if os.path.exists(cache_pred_file):# Check ob Chache-Datei vorhanden
    pred_test = joblib.load(cache_pred_file)
    print(f"Prognosen aus Cache geladen: {cache_pred_file}")
else: # wenn keine Cache-Datei vorhanden ist wird eine neue Prognose der Testdaten erstellt
    t_pred_start = time.time() # Start der Zeitmessung
    pred_test = rf_final.predict(X_test) # Prognose der Testdaten durchführen
    t_pred_end = time.time() # Ende der Zeitmessung
    joblib.dump(pred_test, cache_pred_file) # Erstellung der Testdatei
    print(f"Prognosen berechnet und gespeichert: {cache_pred_file}")
    print(f"Prognosezeit: {t_pred_end - t_pred_start:.1f}s")
#........................................................................................................
# 6. Prognosefehler Validierungsdaten (global)
#........................................................................................................
pred_val = rf_final.predict(X_val) # Prognose der Validierungsdaten durchführen 
rmse_val = np.sqrt(mean_squared_error(y_val, pred_val)) # Prognosefehler berechnen
mae_val  = mean_absolute_error(y_val, pred_val) # Prognosefehler berechnen
print(f"\nRF RMSE (Val): {rmse_val:.2f}")
print(f"RF MAE  (Val): {mae_val:.2f}")
#........................................................................................................
# 7. Prognosefehler für Testdaten (global)
#........................................................................................................
rmse_test = np.sqrt(mean_squared_error(y_test, pred_test))
mae_test  = mean_absolute_error(y_test, pred_test)
print(f"RF RMSE (Test): {rmse_test:.2f}")
print(f"RF MAE  (Test): {mae_test:.2f}")
#........................................................................................................
# 7  Prognosefehler Valdierungsdaten pro Store
#........................................................................................................
val_base = val_base_data.copy() # Kopie erstellen um Original nicht zu überschreiben
val_base['Pred_RF'] = rf_final.predict(X_val) # Speicherung der Ergebnisse in neuer Spalte
# Schleife über alle Stores für Validierungsdaten pro Store (inkl. Fehlermetriken)
# Gruppieren für Stores Prognose vs. tatsächliche Daten
store_val_results = []
for store_id, grp in tqdm(val_base.groupby('Store'), desc="Stores Val auswerten"):
    y_true = grp['Sales'].values
    y_pred = grp['Pred_RF'].values
    store_val_results.append({
        'Store':     store_id,
        'RMSE_Val':  np.sqrt(mean_squared_error(y_true, y_pred)),
        'MAE_Val':   mean_absolute_error(y_true, y_pred)
    })
# Erstellung eines Datensatzes mit Ergebnissen
results_val_df = pd.DataFrame(store_val_results).sort_values('Store') 
print("\nDurchschnitt pro Store (Val):")
print(f"  RMSE: {results_val_df['RMSE_Val'].mean():.2f}")
print(f"  MAE : {results_val_df['MAE_Val'].mean():.2f}")
#........................................................................................................
# 7a. Prognosefehler Testdaten pro Store
#........................................................................................................
test_base_data = test_base_data.copy() # Kopie erstellen um Original nicht zu überschreiben
test_base_data['Pred_RF'] = pred_test # Speicherung der Ergebnisse in neuer Spalte
# Schleife über alle Stores für Testdaten pro Store (inkl. Fehlermetriken)
# Gruppieren für Stores Prognose vs. tatsächliche Daten
store_results = []
for store_id, grp in tqdm(test_base_data.groupby('Store'), desc="Stores Test auswerten"):
    y_t = grp['Sales'].values
    y_p = grp['Pred_RF'].values
    store_results.append({
        'Store':     store_id,
        'RMSE_Test': np.sqrt(mean_squared_error(y_t, y_p)),
        'MAE_Test':  mean_absolute_error(y_t, y_p)
    })
# Erstellung eines Datensatzes mit Ergebnissen
results_rf_df = pd.DataFrame(store_results).sort_values('Store')
print("\nDurchschnitt pro Store (Test):")
print(f"  RMSE: {results_rf_df['RMSE_Test'].mean():.2f}")
print(f"  MAE : {results_rf_df['MAE_Test'].mean():.2f}")


# ### 4.3.1 Aggregierte Umsatzgrafik Random Forest (Liniendiagramm)

# In[53]:


#........................................................................................................
# Ist‑Umsatz aus Test-Set aggregieren (wird nur 1x durchgeführt für alle Grafiken)
#........................................................................................................
actual_agg = (
    test_base_data
      .groupby('Date')['Sales']
      .sum()
      .sort_index()
)
#........................................................................................................
# --- 2. Aggregierte RF‑Forecasts
#........................................................................................................
forecast_agg = (
    test_base_data
    .groupby('Date')['Pred_RF']   # oder 'Pred' falls du die Spalte so genannt hast
    .sum()
    .sort_index()
)
#........................................................................................................
# --- 3. Zielverzeichnis anlegen
#........................................................................................................
output_path = os.path.join(output_dir, 'Aggregierter_Umsatz_RandomForest.png')
#........................................................................................................
# --- 4. Plot erstellen
#........................................................................................................
fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(actual_agg.index,   actual_agg,   label='Ist',   color='black',   linewidth=2)
ax.plot(forecast_agg.index, forecast_agg, label='Prognose',  color='red', linewidth=4)

ax.set_title('Aggregierter Umsatzverlauf: Ist vs. Random Forest Prognose (Testdaten)', pad=10)
ax.set_xlabel('Datum')
ax.set_ylabel('Aggregierter Tagesumsatz in Mio €')
# Legende ohne Rahmen
ax.legend(frameon=False)
# Achsen
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['left'].set_linewidth(1.5)
ax.tick_params(axis='both', which='major', length=5, width=1.5)
# Y‑Achse in Millionen (€) formatieren
ax.yaxis.set_major_formatter(
    mtick.FuncFormatter(lambda x, pos: f'{x/1e6:,.1f}')
)
plt.tight_layout()
# --- 5. Grafik speichern und anzeigen
fig.savefig(output_path, format='png', dpi=900, bbox_inches='tight')
plt.show()


# ## 4.4 XGBoost

# In[54]:


from xgboost import XGBRegressor
#........................................................................................................
# 0. Cache-Dateien
#........................................................................................................
cache_params_file = os.path.join(output_dir, 'xgb_best_params_final.pkl')
cache_pred_val    = os.path.join(output_dir, 'xgb_pred_val_final.pkl')
cache_pred_test   = os.path.join(output_dir, 'xgb_pred_test_final.pkl')
#........................................................................................................
# 1. Datenvorbereitung
#........................................................................................................
# zusätzliche Datenbereinigung (Unendlichkeiten, fehlende Werte) betrifft nur 'Sales_zeitv_7','Sales_gleitMW_7'
for df in (train_base_data, val_base_data, test_base_data):
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

features = [# vollständig vorbereitete Variablen ersetzen
    'Store','DayOfWeek','Year','Month','Day','Customers','Open','Promo','SchoolHoliday',
    'CompetitionDistance','Promo2','YearCOS','MonthCOS','DayCOS','CompetitionOpenAvailable',
    'YearPromo2','MonthPromo2','DayPromo2','Promo2_0',
    'Promo2_Feb,May,Aug,Nov','Promo2_Jan,Apr,Jul,Oct','Promo2_Mar,Jun,Sept,Dec',
    'StoreType_a','StoreType_b','StoreType_c','StoreType_d',
    'Assortment_a','Assortment_b','Assortment_c',
    'StateHoliday_0','StateHoliday_a','StateHoliday_b','StateHoliday_c',
    'Sales_zeitv_7','Sales_gleitMW_7'
]
# Übergabe der Variablen/Zielvariablen an X/Y für Train, Val, Test in 
X_train, y_train = train_base_data[features].values, train_base_data['Sales'].values
X_val,   y_val   = val_base_data  [features].values, val_base_data  ['Sales'].values
X_test,  y_test  = test_base_data [features].values, test_base_data ['Sales'].values
#........................................................................................................
# 2. Defintion für Gittersuche
#........................................................................................................
param_grid = {
    'n_estimators':      [50, 100, 200],
    'max_depth':         [10, 15],
    'learning_rate':     [0.05, 0.1],
    'subsample':         [0.7],
    'colsample_bytree':  [0.7],
    'min_child_weight':  [1, 5]
}
#........................................................................................................
# 3. Durchführen der manauellen Gittersuche 
#........................................................................................................
if os.path.exists(cache_params_file):# Überprüfen ob Cache-Datei vorhanden
    best_params = joblib.load(cache_params_file)
    print(f"Geladene XGB-Hyperparameter aus Cache: {best_params}")
    time_grid = None
else: # Durchführung der manuellen Gittersuche
    best_score = np.inf
    best_params = None
    print("Starte XGB Grid Search auf Validierungsdaten …")
    t_grid_start = time.time()
    # Schleife für alle HP-Kombi's 
    for params in tqdm(list(ParameterGrid(param_grid)), desc="XGB Param-Kombis"):
        model = XGBRegressor( # Model definieren
            **params,
            objective='reg:squarederror',
            n_jobs=-1,
            random_state=42
        ) # modelliertes XGBoost-Modell Trainieren mit jeweiliger HP-Kombi
        model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False) 
        preds_val = model.predict(X_val) # Valdierungsdaten pronostizieren
        rmse_val  = np.sqrt(mean_squared_error(y_val, preds_val))
        if rmse_val < best_score: # Abgleich und Speicherung der besten HP-Kombi
            best_score = rmse_val
            best_params = params
    t_grid_end = time.time() # Ende der Zeitmessung
    time_grid = t_grid_end - t_grid_start # Berechnung der benötigten Zeit
    joblib.dump(best_params, cache_params_file)
    print(f"Beste XGB-Hyperparameter (Val RMSE={best_score:.2f}) gespeichert: {best_params}")
    print(f"Grid Search Dauer: {time_grid:.1f}s")
#........................................................................................................
# 4. Finales Modelltraining
#........................................................................................................
model_final = XGBRegressor(# Finales Modell mit den besten HP aus der manuellen Gittersuche erstellen
    **best_params,
    objective='reg:squarederror',
    n_jobs=-1,
    random_state=42
)
t_train_start = time.time()
model_final.fit(X_train, y_train) # finales Modelltraining
t_train_end = time.time() # Ende der Zeitmessung
time_train = t_train_end - t_train_start # Benötigte Trainingszeit berechnen
print(f"\nTrainingszeit XGB (final): {time_train:.1f}s\n")
#........................................................................................................
# 5a. Prognose auf Validierungsdaten
#........................................................................................................
if os.path.exists(cache_pred_val):# Überprüfung ob Cache-Datei vorhanden
    pred_val = joblib.load(cache_pred_val)
    print(f"Validierungs‑Prognosen aus Cache geladen: {cache_pred_val}")
    time_val_forecast = None
else:
    t_val_forecast_start = time.time() # Start der Zeitmessung
    pred_val = model_final.predict(X_val) # Prognose der Validierungsdaten
    t_val_forecast_end = time.time() # Ende der Zeitmessung
    time_val_forecast = t_val_forecast_end - t_val_forecast_start # Benötigte Zeit berechnen
    joblib.dump(pred_val, cache_pred_val) # Ergebnis Cache-Datei speichern
    print(f"Validierungs‑Prognosen gespeichert: {cache_pred_val}")
    print(f"Prognosezeit (Val): {time_val_forecast:.1f}s")
# Fehlermetriken berechnen
rmse_val = np.sqrt(mean_squared_error(y_val, pred_val))
mae_val  = mean_absolute_error(y_val, pred_val)
print(f"XGB RMSE (Val global): {rmse_val:.2f}")
print(f"XGB MAE  (Val global): {mae_val:.2f}\n")
#........................................................................................................
# 5. Prognose auf Testdaten 
#........................................................................................................
if os.path.exists(cache_pred_test):# Überprüfung ob Cache-Datei vorhanden
    pred_test = joblib.load(cache_pred_test)
    print(f"Test‑Prognosen aus Cache geladen: {cache_pred_test}")
    time_test_forecast = None
else:
    t_test_forecast_start = time.time() # Start der Zeitmessung
    pred_test = model_final.predict(X_test) # Prognose der Testdaten
    t_test_forecast_end = time.time() # Ende der Zeitmessung
    time_test_forecast = t_test_forecast_end - t_test_forecast_start # Benötigte Zeit berechnen
    joblib.dump(pred_test, cache_pred_test) # Ergebnis Cache-Datei speichern
    print(f"Test‑Prognosen gespeichert: {cache_pred_test}")
    print(f"Prognosezeit (Test): {time_test_forecast:.1f}s\n")
# Prognosefehler berechnen
rmse_test = np.sqrt(mean_squared_error(y_test, pred_test))
mae_test  = mean_absolute_error(y_test, pred_test)
print(f"XGB RMSE (Test global): {rmse_test:.2f}")
print(f"XGB MAE  (Test global): {mae_test:.2f}\n")
#........................................................................................................
# 6. Prognosefehler Validierungsdaten (pro Filiale)
#........................................................................................................
val_base = val_base_data.copy() # Kopie erstellen um Original nicht zu überschreiben
val_base['Pred_XGB'] = pred_val # Speicherung der Ergebnisse in neuer Spalte
# Schleife über alle Stores für Validierungsdaten pro Store (inkl. Fehlermetriken)
# Gruppieren für Stores Prognose vs. tatsächliche Daten
store_val_results = []
for store_id, grp in tqdm(val_base.groupby('Store'), desc="Stores Val auswerten"):
    y_t = grp['Sales'].values
    y_p = grp['Pred_XGB'].values
    store_val_results.append({
        'Store':    store_id,
        'RMSE_Val': np.sqrt(mean_squared_error(y_t, y_p)),
        'MAE_Val':  mean_absolute_error(y_t, y_p)
    })
# Erstellung eines Datensatzes mit Ergebnissen
results_val_df = pd.DataFrame(store_val_results).sort_values('Store')
print("Durchschnitt pro Store (Validierung):")
print(f"  RMSE: {results_val_df['RMSE_Val'].mean():.2f}")
print(f"  MAE : {results_val_df['MAE_Val'].mean():.2f}\n")
#........................................................................................................
# 7  Prognosefehler Testdaten (pro Filiale)
#........................................................................................................
test_base = test_base_data.copy() # Kopie erstellen um Original nicht zu überschreiben
test_base['Pred_XGB'] = pred_test # Speicherung der Ergebnisse in neuer Spalte
# Schleife über alle Stores für Testdaten pro Store (inkl. Fehlermetriken)
# Gruppieren für Stores Prognose vs. tatsächliche Daten
store_test_results = []
for store_id, grp in tqdm(test_base.groupby('Store'), desc="Stores Test auswerten"):
    y_t = grp['Sales'].values
    y_p = grp['Pred_XGB'].values
    store_test_results.append({
        'Store':     store_id,
        'RMSE_Test': np.sqrt(mean_squared_error(y_t, y_p)),
        'MAE_Test':  mean_absolute_error(y_t, y_p)
    })
# Erstellung eines Datensatzes mit Ergebnissen
results_xgb_df = pd.DataFrame(store_test_results).sort_values('Store')
print("Durchschnitt pro Store (Test):")
print(f"  RMSE: {results_xgb_df['RMSE_Test'].mean():.2f}")
print(f"  MAE : {results_xgb_df['MAE_Test'].mean():.2f}")


# ### 4.4.1 Aggregierte Umsatzgrafik XGBoost (Liniendiagramm)

# In[55]:


#........................................................................................................
# Ist‑Umsatz aus Test-Set aggregieren (wird nur 1x durchgeführt für alle Grafiken)
#........................................................................................................
actual_agg = (
    test_base_data
      .groupby('Date')['Sales']
      .sum()
      .sort_index()
)
#........................................................................................................
# --- 2. Aggregierte XGB‑Forecasts
#........................................................................................................
forecast_agg = (
    test_base
      .groupby('Date')['Pred_XGB']
      .sum()
      .sort_index()
)
#........................................................................................................
# --- 3. Cache anlegen
#........................................................................................................
output_path = os.path.join(output_dir, 'Aggregierter_Umsatz_XGBoost.png')
#........................................................................................................
# --- 4. Plot erstellen
#........................................................................................................
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(actual_agg.index,   actual_agg,   label='Ist',   color='black',   linewidth=2)
ax.plot(forecast_agg.index, forecast_agg, label='Prognose', color='red', linewidth=4)
ax.set_title('Aggregierter Umsatzverlauf: Ist vs. XGBoost Prognose (Testdaten)', pad=10)
ax.set_xlabel('Datum')
ax.set_ylabel('Aggregierter Tagesumsatz in Mio €')
# Legende ohne Rahmen
ax.legend(frameon=False)
# Achsen
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['left'].set_linewidth(1.5)
ax.tick_params(axis='both', which='major', length=5, width=1.5)
# Y‑Achse in Millionen (€) formatieren
ax.yaxis.set_major_formatter(
    mtick.FuncFormatter(lambda x, pos: f'{x/1e6:,.1f}')
)
plt.tight_layout()
# --- 5. Grafik speichern und anzeigen
fig.savefig(output_path, format='png', dpi=900, bbox_inches='tight')
plt.show()


# ## 4.5 Support Vector Machines

# In[56]:


from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR, LinearSVR
#........................................................................................................
# 0. Cache-Dateien
#........................................................................................................
cache_params_file = os.path.join(output_dir, 'svm_best_params_xtension_final.pkl')
cache_pred_val    = os.path.join(output_dir, 'svm_pred_val_xtension_final.pkl')
cache_pred_test   = os.path.join(output_dir, 'svm_pred_test_xtension_final.pkl')
#........................................................................................................
# 1. Datenvorbereitung
#........................................................................................................
# zusätzliche Datenbereinigung (Unendlichkeiten, fehlende Werte) betrifft nur 'Sales_zeitv_7','Sales_gleitMW_7'
for df in (train_base_data, val_base_data, test_base_data):
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)
features = [# vollständig vorbereitete Variablen ersetzen
    'Store','DayOfWeek','Year','Month','Day','Customers','Open','Promo','SchoolHoliday',
    'CompetitionDistance','Promo2','YearCOS','MonthCOS','DayCOS','CompetitionOpenAvailable',
    'YearPromo2','MonthPromo2','DayPromo2','Promo2_0',
    'Promo2_Feb,May,Aug,Nov','Promo2_Jan,Apr,Jul,Oct','Promo2_Mar,Jun,Sept,Dec',
    'StoreType_a','StoreType_b','StoreType_c','StoreType_d',
    'Assortment_a','Assortment_b','Assortment_c',
    'StateHoliday_0','StateHoliday_a','StateHoliday_b','StateHoliday_c',
    'Sales_zeitv_7','Sales_gleitMW_7'
]
# Übergabe der Variablen/Zielvariablen an X/Y für Train, Val, Test in 
X_train, y_train = train_base_data[features].values, train_base_data['Sales'].values
X_val,   y_val   = val_base_data  [features].values, val_base_data  ['Sales'].values
X_test,  y_test  = test_base_data [features].values, test_base_data ['Sales'].values
#........................................................................................................
# 2. Defintion für Gittersuche
#........................................................................................................
small_param_dist = [
    {'kernel': ['linear'], 'C': [0.1, 1, 10], 'epsilon': [0.01, 0.1]},
    {'kernel': ['poly'],   'C': [0.1, 1, 10], 'epsilon': [0.01, 0.1], 'degree': [2]},
    {'kernel': ['sigmoid'],'C': [0.1, 1, 10], 'epsilon': [0.01, 0.1]}
]
#........................................................................................................
# 3. Durchführen der manauellen Gittersuche 
#........................................................................................................
if os.path.exists(cache_params_file):# Überprüfen ob Cache-Datei vorhanden
    best_params = joblib.load(cache_params_file)
    print(f"Geladene SVM‑Hyperparameter aus Cache: {best_params}")
else: # Durchführung der manuellen Gittersuche
    print("Starte manuelle GridSearch mit Zeitmessung pro Kombination …")
    sample_size = max(100, int(0.1 * len(X_train))) # Durchführung nur mit 10% der Trainingsdaten wg. Kapa
    rng = np.random.RandomState(42) # Für Reproduzierbarkeit
    idx_sample = rng.choice(len(X_train), size=sample_size, replace=False) # Auswahl der Stichprobe für Gittersuche
    X_sub, y_sub = X_train[idx_sample], y_train[idx_sample] # Teildatensatz aus Stichprobe bilden

    best_score = np.inf # Hoher Startwert (für ersten Test relevant)
    best_params = None
    t_grid_start = time.time() # Start der Zeitmessung
    for params in tqdm(list(ParameterGrid(small_param_dist)), desc="Grid-Kombis"): # Schleife für Gittersuche
        params_copy = params.copy()
        kernel_type = params_copy.pop('kernel') # Separierung HP Kernel
        pipe = Pipeline([ # damit Skalierung direkt in das Training integriert ist
            ('scaler', StandardScaler()), # Skalierung der Features
            ('svr', SVR(kernel=kernel_type, **params_copy)) # SVR Model mit spezifischen HP
        ])
        t_start = time.time() # Start der Zeitmessung für das Training
        pipe.fit(X_sub, y_sub) # Model trainieren
        t_end = time.time() # Ende der Zeitmessung
        preds = pipe.predict(X_sub)
        rmse = np.sqrt(mean_squared_error(y_sub, preds)) # Prognosefehler berechnen
        print(f"Kombi: {{'kernel': {kernel_type}, **params_copy}}, RMSE={rmse:.2f}, Dauer: {t_end - t_start:.1f}s")
        if rmse < best_score: # Abgleich und Speicherung der besten HP-Kombi
            best_score = rmse
            best_params = {'kernel': kernel_type, **params_copy}
    t_grid_end = time.time() #Ende der Zeitmessung
    print(f"Beste SVM‑Hyperparameter (RMSE={best_score:.2f}) gespeichert: {best_params}")
    print(f"Grid Search Dauer: {t_grid_end - t_grid_start:.1f}s") # Zeitmessung berechnen und ausgeben
    joblib.dump(best_params, cache_params_file) # Speicherung der Cache-Datei
#........................................................................................................
# 4. Finales Modelltraining
#........................................................................................................
if best_params.get('kernel') == 'linear': # für optimierte Trainingszeit
    print("Verwende LinearSVR für schnelleres Training …")
    model_final = Pipeline([ # finales Modelltraining mit linearem Kernel für schnelles Training
        ('scaler', StandardScaler()),
        ('svr', LinearSVR(
            C=best_params['C'],
            epsilon=best_params['epsilon'],
            max_iter=10000, # maximale Wiederholungen
            tol=1e-3, # Konvergenztoleranz
            random_state=42 # Reproduzierbarkeit
        ))
    ])
else:
    model_final = Pipeline([ # für finales Training nicht mit linearem Kernel
        ('scaler', StandardScaler()),
        ('svr', SVR(**best_params))
    ])
# Zeitmessung Training
t_train_start = time.time() # Start der Zeitmessung
model_final.fit(X_train, y_train) # Training durchführen
t_train_end = time.time() # Ende der Zeitmessung
print(f"\nTrainingszeit finale Modell-Fit: {t_train_end - t_train_start:.1f}s\n")
#........................................................................................................
# 5a. Prognose auf Validierungsdaten
#........................................................................................................
if os.path.exists(cache_pred_val): # Überprüfen ob Cachedatei vorhanden
    pred_val = joblib.load(cache_pred_val)
    time_val_forecast = None
else: # Ansonsten Start der Prognose für die Validierungsdaten
    t_val_start = time.time() # Start der Zeitmessung der Prognose
    pred_val = model_final.predict(X_val) # Prognose der Val.daten
    t_val_end = time.time() # Ende der Zeitmessung
    time_val_forecast = t_val_end - t_val_start # Prognosezeit berechnen
    joblib.dump(pred_val, cache_pred_val) # Cache-Datei speichern
    print(f"Prognosezeit (Val): {time_val_forecast:.1f}s")
# Prognosefehler berechnen für Validierungsdaten
rmse_val = np.sqrt(mean_squared_error(y_val, pred_val))
mae_val  = mean_absolute_error(y_val, pred_val)
print(f"SVM RMSE (Val global): {rmse_val:.2f}")
print(f"SVM MAE  (Val global): {mae_val:.2f}\n")
#........................................................................................................
# 5. Prognose auf Testdaten
#........................................................................................................
if os.path.exists(cache_pred_test):  #Überprüfen ob Cachedatei vorhanden
    pred_test = joblib.load(cache_pred_test)
    time_test_forecast = None
else: # Ansonsten Start der Prognose für die Testdaten
    t_test_start = time.time() # Start der Zeitmessung
    pred_test = model_final.predict(X_test) # Prognose der Testdaten
    t_test_end = time.time() # Ende der Zeitmessung
    time_test_forecast = t_test_end - t_test_start # Prognosezeit berechnen
    joblib.dump(pred_test, cache_pred_test)
    print(f"Prognosezeit (Test): {time_test_forecast:.1f}s")
# Prognosefehler berechnen für Validierungsdaten
rmse_test = np.sqrt(mean_squared_error(y_test, pred_test))
mae_test  = mean_absolute_error(y_test, pred_test)
print(f"SVM RMSE (Test global): {rmse_test:.2f}")
print(f"SVM MAE  (Test global): {mae_test:.2f}\n")
#........................................................................................................
# 6. Prognosefehler Validierungsdaten (pro Store)
#........................................................................................................
val_base = val_base_data.copy() # Kopie erstellen um Original nicht zu überschreiben
val_base['Pred_SVM'] = pred_val # Speicherung der Ergebnisse in neuer Spalte
# Schleife über alle Stores für Validierungsdaten pro Store (inkl. Fehlermetriken)
# Gruppieren für Stores Prognose vs. tatsächliche Daten
store_val_results = []
for store_id, grp in tqdm(val_base.groupby('Store'), desc="Stores Val"):
    store_val_results.append({
        'Store':    store_id,
        'RMSE_Val': np.sqrt(mean_squared_error(grp['Sales'], grp['Pred_SVM'])),
        'MAE_Val':  mean_absolute_error(grp['Sales'], grp['Pred_SVM'])
    })
# Erstellung eines Datensatzes mit Ergebnissen
results_val_df = pd.DataFrame(store_val_results).sort_values('Store')
print("Durchschnitt pro Store (Val): RMSE "
      f"{results_val_df['RMSE_Val'].mean():.2f}, MAE {results_val_df['MAE_Val'].mean():.2f}\n")
#........................................................................................................
# 7  Prognosefehler Testdaten (pro Store)
#........................................................................................................
test_base = test_base_data.copy() # Kopie erstellen um Original nicht zu überschreiben
test_base['Pred_SVM'] = pred_test # Speicherung der Ergebnisse in neuer Spalte
# Schleife über alle Stores für Validierungsdaten pro Store (inkl. Fehlermetriken)
# Gruppieren für Stores Prognose vs. tatsächliche Daten
store_test_results = []
for store_id, grp in tqdm(test_base.groupby('Store'), desc="Stores Test"):
    store_test_results.append({
        'Store':     store_id,
        'RMSE_Test': np.sqrt(mean_squared_error(grp['Sales'], grp['Pred_SVM'])),
        'MAE_Test':  mean_absolute_error(grp['Sales'], grp['Pred_SVM'])
    })
# Erstellung eines Datensatzes mit Ergebnissen
results_svm_df = pd.DataFrame(store_test_results).sort_values('Store')
print("Durchschnitt pro Store (Test): RMSE "
      f"{results_svm_df['RMSE_Test'].mean():.2f}, MAE {results_svm_df['MAE_Test'].mean():.2f}")


# ### 4.5.1 Aggregierte Umsatzgrafik SVM (Liniendiagramm)

# In[57]:


#........................................................................................................
# --- 1. Aggregierte Umsätze aus Test-Set
#........................................................................................................
actual_agg = (
    test_base_data
      .groupby('Date')['Sales']
      .sum()
      .sort_index()
)
#........................................................................................................
# --- 2. Aggregierte SVM‑Forecasts
#........................................................................................................
forecast_svm_agg = (
    test_base
      .groupby('Date')['Pred_SVM']
      .sum()
      .sort_index()
)
#........................................................................................................
# --- 3. Zielverzeichnis anlegen
#........................................................................................................
output_path = os.path.join(output_dir, 'Aggregierter_Umsatz_SVM.png')
#........................................................................................................
# --- 4. Plot erstellen
#........................................................................................................
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(actual_agg.index,       actual_agg,       label='Ist',        color='black',   linewidth=2)
ax.plot(forecast_svm_agg.index, forecast_svm_agg, label='Prognose', color='red', linewidth=4)
ax.set_title('Aggregierter Umsatzverlauf: Ist vs. SVM Prognose (Testdaten)', pad=10)
ax.set_xlabel('Datum')
ax.set_ylabel('Aggregierter Tagesumsatz in Mio €')
# Legende ohne Rahmen
ax.legend(frameon=False)
# Achsen
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['left'].set_linewidth(1.5)
ax.tick_params(axis='both', which='major', length=5, width=1.5)
# Y‑Achse in Millionen (€) formatieren
ax.yaxis.set_major_formatter(
    mtick.FuncFormatter(lambda x, pos: f'{x/1e6:,.1f}')
)
plt.tight_layout()
#........................................................................................................
# --- 5. Grafik speichern und anzeigen
#........................................................................................................
fig.savefig(output_path, format='png', dpi=900, bbox_inches='tight')
plt.show()


# ## 4.6 Multilayer Perceptron

# In[ ]:


import random
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning) # Unterdrücken von Warnungen
#........................................................................................................
# 0. Cache-Dateien
#........................................................................................................
cache_params_file = os.path.join(output_dir, 'mlp_best_params_final.pkl')
cache_pred_val    = os.path.join(output_dir, 'mlp_pred_val_final.pkl')
cache_pred_test   = os.path.join(output_dir, 'mlp_pred_test_final.pkl')
#........................................................................................................
# 1. Datenvorbereitung
#........................................................................................................
# zusätzliche Datenbereinigung (Unendlichkeiten, fehlende Werte) betrifft nur 'Sales_zeitv_7','Sales_gleitMW_7'
for df in (train_base_data, val_base_data, test_base_data):
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

features = [ # vollständig vorbereitete Variablen ersetzen
    'Store','DayOfWeek','Year','Month','Day','Customers','Open','Promo','SchoolHoliday',
    'CompetitionDistance','Promo2','YearCOS','MonthCOS','DayCOS','CompetitionOpenAvailable',
    'YearPromo2','MonthPromo2','DayPromo2','Promo2_0',
    'Promo2_Feb,May,Aug,Nov','Promo2_Jan,Apr,Jul,Oct','Promo2_Mar,Jun,Sept,Dec',
    'StoreType_a','StoreType_b','StoreType_c','StoreType_d',
    'Assortment_a','Assortment_b','Assortment_c',
    'StateHoliday_0','StateHoliday_a','StateHoliday_b','StateHoliday_c',
    'Sales_zeitv_7','Sales_gleitMW_7'
]
# Übergabe der Variablen/Zielvariablen an X/Y für Train, Val, Test in 
X_train, y_train = train_base_data[features].values, train_base_data['Sales'].values
X_val,   y_val   = val_base_data[features].values,   val_base_data['Sales'].values
X_test,  y_test  = test_base_data[features].values,  test_base_data['Sales'].values
# Daten skalieren, damit Gewichtungen richtig berechnet werden
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled   = scaler.transform(X_val)
X_test_scaled  = scaler.transform(X_test)
#........................................................................................................
# 2. Defintion für Gittersuche
#........................................................................................................
param_grid = {
    'hidden_layer_sizes': [(50,), (100,), (50, 50), (100, 50)],
    'activation':         ['relu', 'tanh'],
    'alpha':              [1e-4, 1e-3, 1e-2],
    'learning_rate_init': [1e-3, 1e-2],
    'max_iter':           [500]
}
# Deaktivierung internes Early Stopping 
misc_params = {'tol': 0.0, 'early_stopping': False}
# Einstellungen für Early Stopping und Suche
patience      = 10 # Anzahl Durchläufe ohne Verbesserung 
tol_improve   = 1e-5 # Konvergenztoleranz
max_epochs    = 300 # höchstens 300 Iterationen
n_iter_search = 48 # Anzahl HP-Kombis (wurde für Testzwecke integriert)
#........................................................................................................
# 3. Durchführen der manauellen Gittersuche mit manuellem Eary Stopping 
#........................................................................................................
if os.path.exists(cache_params_file): # Überprüfen ob Cache-Datei vorhanden
    best_params = joblib.load(cache_params_file)
    print(f"[Cache] Beste Parameter geladen aus {cache_params_file}: {best_params}")
else: # Durchführung der manuellen Gittersuche
    # Suchraum definieren. Gab die Möglichkeit das Training zu begrenzen (für Testzwecke integriert)
    all_params    = list(ParameterGrid(param_grid))
    search_params = (random.sample(all_params, n_iter_search)
                     if len(all_params) > n_iter_search
                     else all_params)

    print(f"Keine Cache-Datei gefunden, starte manuelle Grid Search ({len(search_params)} Konfigurationen)")
    best_score  = np.inf # Hoher Startwert (für ersten Test relevant)
    best_params = None

    for i, params in enumerate(search_params, 1): # Schleife für Gittersuche (Testen aller HP-Kombi's)
        print(f"\nTest {i}/{len(search_params)}: {params}")
        model = MLPRegressor(# neues Model mit HP's erstellen
            random_state=42, # Reproduzierbarkeit
            verbose=False, # keine Zwischenergebnisse
            warm_start=True, # Gewichte bleiben erhalten (für optimierte Berechnungszeit)
            shuffle=True,
            **params # HP für Gittersuche
        )
        best_val_rmse = np.inf # Hoher Startwert (für ersten Test relevant)
        best_weights  = None
        no_improve    = 0
        # innere Schleife für Training in Epochen und manuellem Early Stopping
        for epoch in range(1, max_epochs + 1): 
            model.max_iter = 1 # Trainieren von nur einer Iteration pro Durchlauf
            model.fit(X_train_scaled, y_train) # Training durchführen
            preds = model.predict(X_val_scaled) # Prognose durchführen
            rmse  = np.sqrt(mean_squared_error(y_val, preds)) # Prognosefehler berechnen
            # Abgleich für manuelles "Early Stopping", ob Verbesserung im Sinne der Konvergenztoleranz erzielt wird 
            if best_val_rmse - rmse > tol_improve:
                best_val_rmse = rmse
                no_improve    = 0
                # Wiederherstellen der besten Gewichte
                best_weights = {
                    'coefs_':      [c.copy() for c in model.coefs_],
                    'intercepts_': [b.copy() for b in model.intercepts_]
                }
            else:
                no_improve += 1 # Early Stopping Zähler +1

            if no_improve >= patience:
                print(f"Stopp bei Epoche {epoch}, keine Verbesserung seit {patience} Runden.")
                break

        # Gewichte zurücksetzen
        model.coefs_      = best_weights['coefs_']
        model.intercepts_ = best_weights['intercepts_']
        print(f"-> Best Val RMSE: {best_val_rmse:.4f}")
        # Speicherung der besten Parameter
        if best_val_rmse < best_score:
            best_score, best_params = best_val_rmse, params

    joblib.dump(best_params, cache_params_file)
    print(f"[Cache] Beste Parameter (Val RMSE={best_score:.4f}) gespeichert in {cache_params_file}")

#........................................................................................................
# # 4. Finales Modelltraining mit manuellem Early Stopping
#........................................................................................................
print("\nStarte finales Training mit bestem Params und manuellem Early Stopping...")
model_final = MLPRegressor( # Modell mit besten HPs erstellen
    random_state=42,
    verbose=False,
    warm_start=True,
    shuffle=True,
    **best_params
)
best_val_rmse = np.inf # Hoher Startwert (für ersten Test relevant)
no_improve    = 0
best_weights  = None

t_train_start = time.time() # Startzeit Training
for epoch in range(1, max_epochs + 1): # Modell mit besten HP's Trainieren
    model_final.max_iter = 1 # Trainieren von nur einer Iteration pro Durchlau
    model_final.fit(X_train_scaled, y_train) # Modell trainieren
    preds_val = model_final.predict(X_val_scaled) # Prognose durchführen
    rmse_val  = np.sqrt(mean_squared_error(y_val, preds_val)) # Prognosefehler berechnen
# Early Stopping 
    if best_val_rmse - rmse_val > tol_improve:
        best_val_rmse = rmse_val
        no_improve    = 0
        best_weights = {
            'coefs_':      [c.copy() for c in model_final.coefs_],
            'intercepts_': [b.copy() for b in model_final.intercepts_]
        }
    else:
        no_improve += 1

    if no_improve >= patience:
        print(f"Finales Training stopp bei Epoche {epoch} (keine Verbesserung seit {patience}).")
        break

t_train_end = time.time()
print(f"Finales Training beendet nach {epoch} Epochen in {t_train_end - t_train_start:.1f}s.")

# Gewichte zurücksetzen
model_final.coefs_      = best_weights['coefs_']
model_final.intercepts_ = best_weights['intercepts_']

#........................................................................................................
# 5a. Prognose auf Validierungsdaten
# 5. Prognose auf Testdaten
#........................................................................................................
def eval_and_cache(X, y, cache_file, desc): # Prüfen ob Cachedatei vorhanden und ggf. einfügen
    if os.path.exists(cache_file):
        y_pred = joblib.load(cache_file)
        print(f"[Cache] {desc} geladen.")
    else:
        t0 = time.time() # Start Prognose Validierungsdaten
        y_pred = model_final.predict(X) # Prognose erstellen
        joblib.dump(y_pred, cache_file) # Ergebnisse in Cache-Datei speichern
        print(f"[Cache] {desc} gespeichert in {cache_file}. Dauer: {time.time()-t0:.1f}s")
    rmse = np.sqrt(mean_squared_error(y, y_pred)) # Prognosefehler berechnen
    mae  = mean_absolute_error(y, y_pred) # Prognosefehler berechnen
    print(f"{desc}: RMSE={rmse:.2f}, MAE={mae:.2f}")
    return y_pred # Prognose zurückgegeben
# Laden oder Berechnen der Prognosen
pred_val  = eval_and_cache(X_val_scaled, y_val, cache_pred_val,  'Validierung')
pred_test = eval_and_cache(X_test_scaled, y_test, cache_pred_test, 'Test')

#........................................................................................................
# 6. Prognosefehler Validierungsdaten pro Store
# 7  Prognosefehler Testdaten pro Store
#........................................................................................................
def store_metrics(df, pred_col, true_col): # Daten nach Store gruppieren
    results = []
    for sid, grp in df.groupby('Store'):
        y_t = grp[true_col].values
        y_p = grp[pred_col].values
        # Ausgabe der Prognosefehler pro Store
        results.append({
            'Store': sid,
            'RMSE':  np.sqrt(mean_squared_error(y_t, y_p)),
            'MAE':   mean_absolute_error(y_t, y_p)
        })
    return pd.DataFrame(results) # Datensatz mit Ergebnissen zurückgeben

val_df = val_base_data.copy()
val_df['Pred'] = pred_val
print("\nDurchschnitt Validierung pro Store:", store_metrics(val_df, 'Pred', 'Sales')['RMSE'].mean())

test_df = test_base_data.copy()
test_df['Pred'] = pred_test
print("Durchschnitt Test pro Store:", store_metrics(test_df, 'Pred', 'Sales')['RMSE'].mean())


# In[ ]:


# 7a. Prognosefehler Validierungs- und Testdaten pro Store
val_metrics  = store_metrics(val_df,  'Pred', 'Sales')
test_metrics = store_metrics(test_df, 'Pred', 'Sales')
#Durchschnitt RMSE und MAE pro Store ausgeben
print(f"Durchschnitt Validierung pro Store: RMSE={val_metrics['RMSE'].mean():.2f}, MAE={val_metrics['MAE'].mean():.2f}")
print(f"Durchschnitt Test pro Store:        RMSE={test_metrics['RMSE'].mean():.2f}, MAE={test_metrics['MAE'].mean():.2f}")


# ### 4.6.1 Aggregierte Umsatzgrafik MLP (Liniendiagramm)

# In[ ]:


#........................................................................................................
# --- 1. Aggregierte Umsätze aus Test-Set
#........................................................................................................
actual_agg = (
    test_base_data
      .groupby('Date')['Sales']
      .sum()
      .sort_index()
)
#........................................................................................................
# --- 2. Aggregierte MLP-Prognosen
#........................................................................................................
forecast_mlp_agg = (
    test_df
      .groupby('Date')['Pred']
      .sum()
      .sort_index()
)
#........................................................................................................
# --- 3. Zielverzeichnis anlegen
#........................................................................................................
output_path = os.path.join(output_dir, 'Aggregierter_Umsatz_MLP.png')
#........................................................................................................
# Grafik erstellen
#........................................................................................................
fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(actual_agg.index,       actual_agg,       label='Ist', color='black',      linewidth=2)
ax.plot(forecast_mlp_agg.index, forecast_mlp_agg, label='Prognose', color='red',     linewidth=4)
ax.set_title('Aggregierter Umsatzverlauf: Ist vs. MLP Prognose (Testdaten)', pad=10)
ax.set_xlabel('Datum')
ax.set_ylabel('Aggregierter Tagesumsatz in Mio €')
# Legende ohne Rahmen
ax.legend(frameon=False)
# Achsen
for spine in ['top', 'right']:
    ax.spines[spine].set_visible(False)
ax.spines['bottom'].set_linewidth(1.5)
ax.spines['left'].set_linewidth(1.5)
ax.tick_params(axis='both', which='major', length=5, width=1.5)
# Y-Achse in Millionen (€) formatieren
ax.yaxis.set_major_formatter(
    mtick.FuncFormatter(lambda x, pos: f'{x/1e6:,.1f}')
)
plt.tight_layout()
# --- 5. Grafik speichern und anzeigen
fig.savefig(output_path, format='png', dpi=900, bbox_inches='tight')
plt.show()


# ## 4.8 Boxplot Testdaten

# In[ ]:


#........................................................................................................
# Plot erstellen
#........................................................................................................
fig, ax = plt.subplots(figsize=(8, 6))        # Definition Zeichenfläche und Achse
sns.boxplot(y=test_base_data['Sales'],   # Boxplot erstellen aus Variable
   color='skyblue',                                # Farbe der Boxfläche
   boxprops=dict(edgecolor='black', linewidth=2),  # Rand der Box schwarz 2pt dick
   whiskerprops=dict(color='black', linewidth=2),  # Antennen
   capprops=dict(color='black', linewidth=2),      # Balken an den Enden
   medianprops=dict(color='black', linewidth=2),   # Medianlinie
   flierprops=dict(markeredgecolor='black',
                   markerfacecolor='none') # Ausreißerpunkte Füllung transparent
)          
ax.set_title('Boxplot der Variable: Sales der Testdaten') # Titelbeschriftung
ax.set_ylabel('Tagesumsatz der Testdaten') # Achsenbeschriftung
plt.tight_layout() #Minimierung überschüssige Ränder
#........................................................................................................
# Speicherung der Grafik im Zielverzeichnis
#........................................................................................................
# Grafik im Dateiformat PNG speichern
output_path = os.path.join(output, 'Boxplot_Variable Sales der Testdaten.png')
fig.savefig(output_path, format='png', dpi=600, bbox_inches='tight')
# Plot anzeigen
plt.show()


# ### 4.8.1 Statistiken Boxplot Sales der Testdaten

# In[ ]:


from matplotlib.cbook import boxplot_stats
# Boxplot-Statistiken berechnen
stats = boxplot_stats(test_base_data['Sales'], whis=1.5)[0]
# Ausgabe
print(f"Quartil 1 25% = {stats['q1']}")
print(f"Median        = {stats['med']}")
print(f"Quarti 3 75%  = {stats['q3']}")
print(f"Whisker Low   = {stats['whislo']}   (unteres Whisker-Ende)")
print(f"Whisker High  = {stats['whishi']}   (oberes Whisker-Ende)")
n_outliers = len(stats['fliers'])
print(f"Anzahl Ausreißer = {n_outliers}")
n_sales = len(test_base_data['Sales'])
print(f"Anzahl Sales = {n_sales}")

