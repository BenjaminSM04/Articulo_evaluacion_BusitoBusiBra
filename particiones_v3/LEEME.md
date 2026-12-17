# Particiones del protocolo v3

Listas de identificadores usadas en el reanálisis v3 (BUSI → BUS-BRA). No contienen imágenes, máscaras ni
predicciones: los conjuntos deben descargarse de sus fuentes originales (Curated BUSI, Zenodo 10.5281/zenodo.19047974;
BUS-BRA, Zenodo 10.5281/zenodo.8231412).

| Archivo | Contenido |
|---|---|
| `curated_busi_particion_fuente.csv` | 358 imágenes de Curated BUSI: identificador Curated BUSI, nombre original en BUSI, clase, grupo de imágenes relacionadas y partición (entrenamiento 229, validación 57, prueba interna 72; semilla 20260723). Las 28 imágenes excluidas no figuran. |
| `busbra_particion_objetivo.csv` | 1875 imágenes de BUS-BRA: nombre de imagen, paciente, clase y partición (adaptación 532 pacientes, calibración 106, prueba histórica 426), disjuntas por paciente. |
| `busbra_ajuste_fino_asignaciones.csv` | Pacientes etiquetados en cada subconjunto de ajuste fino (semillas 17, 42, 73, 101 y 202; presupuestos 5 %, 10 % y 20 %), con su rol (entrenamiento o validación). Los subconjuntos son anidados. |
| `SHA256SUMS.txt` | Sumas SHA-256 de los CSV. |

Generadas a partir de `results/publication_v3_5seed/splits/` (no versionado) con los mismos datos usados en el análisis.
