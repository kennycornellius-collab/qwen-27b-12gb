"""Project folder, so that everything works from wherever the repo was cloned."""
import os
ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\","/"); R=ROOT+"/"
os.makedirs(R+"logs",exist_ok=True); os.makedirs(R+"models",exist_ok=True)
