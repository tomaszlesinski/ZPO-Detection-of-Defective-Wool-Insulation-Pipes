# Project: Detection of Defective Wool Insulation Pipes

Klasyfikacja binarna otulin z wełny mineralnej (Rockwool) na obrazy poprawne (`0`) i wadliwe (`1`) w rozdzielczości natywnej `256×256 px`.

## Rozwiązanie docelowe i wyniki

Wybrano lekki model **EfficientNet-B0** (Fold 5 z 5-krotnej stratyfikowanej walidacji krzyżowej), trenowany w PyTorch Lightning z ważoną funkcją straty `BCEWithLogitsLoss` (`pos_weight = 9.0`), optymalizatorem `AdamW` (`lr = 1e-4`, `weight_decay = 1e-3`, `dropout = 0.3`), kosinusowym wygaszaniem tempa uczenia oraz augmentacjami zachowującymi geometrię otuliny (odbicia, odbicie lustrzane brzegów przed obrotem do `15°`, `ColorJitter`, łagodny `RandomErasing`).

| Zbiór / metryka | Wynik |
| --- | --- |
| 5-fold CV OOF (`N = 500`, próg `0.50`) | `F1 = 0.8444` (`Precision = 0.9500`, `Recall = 0.7600`, `Accuracy = 97.2%`, `PR-AUC = 0.8263`, `ROC-AUC = 0.9140`) |
| Najlepszy fold walidacyjny (Fold 5) | `F1 = 0.9000` (`PR-AUC = 0.9006`, `ROC-AUC = 0.9578`) |
| Prywatny zbiór testowy (`N = 200`, serwer `zpo.putvision.pl`) | **`Test F1 = 0.7861`** |
| Rozmiar wyeksportowanego modelu ONNX | **`15.30 MB`** (limit serwera: `100 MB`) |

## Zawartość repozytorium

- `projekt.py` – kompletny pipeline (dane, augmentacje, trening 5-fold CV, krzywe uczenia, panel Grad-CAM, eksport ONNX z wbudowaną normalizacją).
- `config.yaml` – konfiguracja ścieżek, hiperparametrów i augmentacji.
- `Lesinski_Tomasz_project_1_report.pdf` – 2-stronicowy raport techniczny z analizą krzywych uczenia, mapami Grad-CAM, porównaniem architektur, ablacjami i wynikami z serwera testowego.
- `model_effnet_fold5.onnx` – gotowy model ONNX przyjmujący surowe piksele RGB `0–255` `(N, 3, 256, 256)` i zwracający dwuelementowe logity pod `argmax`.
- `checkpoints/fold5_efficientnet_b0.ckpt` – zapisany najlepszy checkpoint PyTorch Lightning (Fold 5).
- `outputs/` – krzywe uczenia (`fig_curves.png`), panel Grad-CAM (`fig_gradcam.png`) oraz podsumowanie CV (`cv_summary.json`).

> **Uwaga:** Katalog `wool_pipes_dataset/` nie jest dołączony do repozytorium.

## Uruchomienie

Po umieszczeniu zbioru w katalogu `wool_pipes_dataset/`:

```bash
# Pełny trening 5-fold CV + krzywe uczenia + panel Grad-CAM + eksport ONNX
python projekt.py --train --gradcam --export

# Wygenerowanie panelu Grad-CAM dla zapisanego checkpointu Fold 5
python projekt.py --gradcam --fold 5

# Eksport zapisanego checkpointu Fold 5 do ONNX
python projekt.py --export --fold 5
```
