# Chilean Spiders API

API que identifica arácnidos chilenos a partir de imágenes, desarrollada con con FastAPI y PyTorch. Al recibir una foto, la compara con un conjunto de 50 clases (familia, género y especie) por *k* vecinos más próximos, usando embeddings de una [ResNet50](https://docs.pytorch.org/vision/main/models/generated/torchvision.models.resnet50.html) entrenada con *deep metric learning* sobre una +15.000 fotografías de arácnidos presentes en Chile.

Es utilizada por la Dash app [Identifica esa araña](https://github.com/Orion89/chilean-spiders-dash), a la cual se accede [acá](https://spiders-chile.up.railway.app/).

## Cómo funciona

1. La imagen subida se preprocesa con las transformaciones por defecto de *ResNet50*.
2. El modelo genera un embedding de 1024 dimensiones, que se normaliza.
3. Se calculan las distancias euclidianas (al cuadrado) contra los embeddings del entrenamiento.
4. La respuesta incluye los 5 vecinos más próximos: el nombre de su clase y su índice.

## Ejecución

### Local

Requiere Python 3.9.

```bash
pip install -r requirements.txt
uvicorn main:app --host 0.0.0.0 --port 8000
```

### Docker

```bash
docker build -t chilean-spiders-api .
docker run -p 8000:8000 chilean-spiders-api
```

## Endpoints

| Método | Ruta | Descripción |
|---|---|---|
| GET | `/` | Información general del modelo |
| GET | `/get_train_classes/` | Lista de clases del entrenamiento |
| POST | `/send_img/` | Enviar una imagen y recibir los 5 vecinos más próximos |
| POST | `/get_img_embedding/` | Enviar una imagen y recibir su embedding |
| POST | `/send_nearest_imgs/` | Recibir un índice y devolver la imagen de entrenamiento asociada |

## Estructura

```
main.py                  aplicación FastAPI y endpoints
feature_extractors/      modelo ResNet50 y funciones de embeddings
schemas/                 modelos Pydantic de las respuestas
utils/                   dataset y distancia euclidiana propia
file_paths/              rutas a datos y modelos (Windows/Linux)
data/                    diccionarios de clases y rutas de imágenes
static/                  modelo entrenado y embeddings precalculados
```