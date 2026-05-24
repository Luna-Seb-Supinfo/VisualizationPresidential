import kagglehub
from pathlib import Path
import pandas as pd

path = kagglehub.dataset_download("adhok93/presidentialaddress")
print("Fichier téléchargé à l'emplacement suivant : " + path)