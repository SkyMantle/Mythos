# Mythos

Аналоговий FPV-сканер у [`fpvscan/`](fpvscan/): 400 МГц — 6 ГГц,
bladeRF 2.0 micro xA4, веб-консоль. Приймач тільки слухає.

Операторський і розробницький опис — [`fpvscan/README.md`](fpvscan/README.md).
Параметри за замовчуванням — [`fpvscan/config.yaml`](fpvscan/config.yaml);
не копіюй числа з цього індексу, вони живуть там.

```bash
cd fpvscan
python scripts/selftest.py                 # тракт без плати
python run.py --driver sim                 # http://127.0.0.1:8080
python scripts/doctor.py                   # бібліотека / плата / FPGA
```
