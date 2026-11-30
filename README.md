# Log de tareas realizadas PE102

Cuadernos ejecutados en Google Colab.

## Índice

1. [Análisis de sentimientos](#1-análisis-de-sentimientos)
2. [Detección de objetos en imágenes](#2-detección-de-objetos-en-imágenes)
3. [Imagen a texto (OCR)](#3-imagen-a-texto-ocr)
4. [Imagen a texto (Leyenda)](#4-imagen-a-texto-leyenda)
5. [Generación de imágenes](#5-generación-de-imágenes)
6. [Texto a texto con LLM](#6-texto-a-texto-con-llm)

---

**Nota sobre la instalación:** la primera celda instala `transformers` desde GitHub, que ahora es la versión 5. Esa versión ya no tiene el pipeline de traducción y la celda de traducir daba este error:

```
KeyError: 'The task translation has been removed from transformers. Use the `text-generation` pipeline with a chat model instead. See the migration guide for more details: https://github.com/huggingface/transformers/blob/main/MIGRATION_GUIDE_V5.md#pipelines'
```

![Error de traducción](imagenes/01-sentimientos/03-traduccion-error-transformers-v5.png)

Lo solucioné cambiando la primera celda por `!pip -q install "transformers<5"` y reiniciando la sesión. Los resultados de los clasificadores salen iguales con las dos versiones.

## 1. Análisis de sentimientos

Usé dos frases positivas que dicen lo mismo, pero la primera tiene una negación, para ver si los modelos la entienden:

- `text_1 = "El concierto de anoche fue increíble, no paré de bailar."`
- `text_2 = "El concierto de anoche fue increíble, bailé toda la noche."`

### Positivo / negativo (SaBERT)

```
Device set to use cpu
[{'label': 'Negative', 'score': 0.9991241097450256}]
[{'label': 'Positive', 'score': 0.9978681802749634}]
```

![SaBERT](imagenes/01-sentimientos/04-sabert-transformers-v4.png)

La primera frase la clasifica como negativa con un 99,9 % de seguridad, cuando es claramente positiva. Sin el "no", la segunda sale positiva. Parece que el modelo se fija en el "no" y no entiende que "no paré de bailar" significa que bailé mucho. Lo que más me llama la atención es que se equivoca casi con total seguridad.

### Puntuaciones (nlptown)

```
Device set to use cpu
[{'label': '5 stars', 'score': 0.6230103969573975}]
[{'label': '5 stars', 'score': 0.7488155961036682}]
```

![nlptown](imagenes/01-sentimientos/05-nlptown-transformers-v4.png)

Este modelo sí acierta y da 5 estrellas a las dos. Aun así, con la negación está menos seguro (62 % frente a 75 %).

### Puntuaciones en inglés

```
/usr/local/lib/python3.13/dist-packages/transformers/models/marian/tokenization_marian.py:175: UserWarning: Recommended: pip install sacremoses.
  warnings.warn("Recommended: pip install sacremoses.")
Device set to use cpu

Last night's concert was amazing, I didn't stop dancing. [{'label': '5 stars', 'score': 0.7628265023231506}]
Last night's concert was amazing, I danced all night. [{'label': '5 stars', 'score': 0.8526803851127625}]
```

![Traducción](imagenes/01-sentimientos/06-traduccion-transformers-v4.png)

La traducción es correcta en las dos frases. En inglés vuelve a dar 5 estrellas, pero con más seguridad que en español (76 % y 85 %), seguramente porque estos modelos se entrenan con más texto en inglés. La frase con negación sigue teniendo menos puntuación.

| | SaBERT | nlptown (ES) | nlptown (EN) |
|---|---|---|---|
| text_1 (con "no") | Negative 0,999 | 5 stars 0,62 | 5 stars 0,76 |
| text_2 | Positive 0,998 | 5 stars 0,75 | 5 stars 0,85 |

## 2. Detección de objetos en imágenes

Usé esta imagen de Pixabay con dos perros y dos gatos:

```python
url = "https://cdn.pixabay.com/photo/2018/10/01/09/21/pets-3715733_1280.jpg"
```

```
Some weights of the model checkpoint at facebook/detr-resnet-50 were not used when initializing DetrForObjectDetection: ['model.backbone.conv_encoder.model.layer1.0.downsample.1.num_batches_tracked', 'model.backbone.conv_encoder.model.layer2.0.downsample.1.num_batches_tracked', 'model.backbone.conv_encoder.model.layer3.0.downsample.1.num_batches_tracked', 'model.backbone.conv_encoder.model.layer4.0.downsample.1.num_batches_tracked']
- This IS expected if you are initializing DetrForObjectDetection from the checkpoint of a model trained on another task or with another architecture (e.g. initializing a BertForSequenceClassification model from a BertForPreTraining model).
- This IS NOT expected if you are initializing DetrForObjectDetection from the checkpoint of a model that you expect to be exactly identical (initializing a BertForSequenceClassification model from a BertForSequenceClassification model).
Device set to use cpu

Number of detected objects: 4

[{'score': 0.9987105131149292,
  'label': 'cat',
  'box': {'xmin': 847, 'ymin': 555, 'xmax': 1157, 'ymax': 796}},
 {'score': 0.9851645231246948,
  'label': 'dog',
  'box': {'xmin': 292, 'ymin': 317, 'xmax': 580, 'ymax': 804}},
 {'score': 0.9977067708969116,
  'label': 'cat',
  'box': {'xmin': 164, 'ymin': 428, 'xmax': 367, 'ymax': 793}},
 {'score': 0.9965014457702637,
  'label': 'dog',
  'box': {'xmin': 573, 'ymin': 248, 'xmax': 859, 'ymax': 796}}]
```

![Detección de objetos](imagenes/02-deteccion/deteccion-etiquetada.png)

Detecta los cuatro animales y acierta en todos, con más de un 98 % de seguridad. Los recuadros se ajustan bien aunque el gato de la izquierda y el caniche están pegados y sus cajas se solapan un poco. El que tiene menos puntuación es el caniche (0,985), supongo que porque su pelo rizado y gris se parece menos a un perro "típico" que el corgi.

## 3. Imagen a texto (OCR)

Escribí mi nombre a mano en un papel, le hice una foto y la recorté a la línea de texto. Como el cuaderno carga la imagen desde una URL, cambié esa celda para subir el archivo a Colab:

```python
# Upload a handwritten image
from google.colab import files
uploaded = files.upload()
image = Image.open(next(iter(uploaded))).convert("RGB")
```

```
manuscrito-recortado.jpg(image/jpeg) - 43672 bytes, last modified: n/a - 100% done
Saving manuscrito-recortado.jpg to manuscrito-recortado.jpg
```

![Texto manuscrito](imagenes/03-ocr/manuscrito-recortado.jpg)

```
config.json: 
 4.17k/? [00:00<00:00, 419kB/s]
model.safetensors: 100%
 1.33G/1.33G [00:28<00:00, 53.9MB/s]

Some weights of VisionEncoderDecoderModel were not initialized from the model checkpoint at microsoft/trocr-base-handwritten and are newly initialized: ['encoder.pooler.dense.bias', 'encoder.pooler.dense.weight']
You should probably TRAIN this model on a down-stream task to be able to use it for predictions and inference.

generation_config.json: 100%
 190/190 [00:00<00:00, 17.8kB/s]
tokenizer_config.json: 
 1.12k/? [00:00<00:00, 101kB/s]
vocab.json: 
 899k/? [00:00<00:00, 47.2MB/s]
merges.txt: 
 456k/? [00:00<00:00, 30.1MB/s]
special_tokens_map.json: 100%
 772/772 [00:00<00:00, 74.2kB/s]
preprocessor_config.json: 100%
 224/224 [00:00<00:00, 26.0kB/s]

Device set to use cpu

[{'generated_text': 'Yared Ramos .'}]
```

Reconoce el texto perfectamente, incluidas las mayúsculas, aunque sea un nombre propio en español y la "s" final esté bastante cerrada. El único fallo es que añade un punto al final que no está en la imagen, probablemente porque se entrenó con frases que suelen acabar en punto. El aviso de los pesos sin inicializar es de una capa (`pooler`) que no se usa para generar el texto, así que no afecta.

## 4. Imagen a texto (Leyenda)

Misma imagen del apartado 2 (`image_sl`).

```
config.json: 
 4.61k/? [00:00<00:00, 498kB/s]

/usr/local/lib/python3.13/dist-packages/transformers/models/auto/modeling_auto.py:2284: FutureWarning: The class `AutoModelForVision2Seq` is deprecated and will be removed in v5.0. Please use `AutoModelForImageTextToText` instead.
  warnings.warn(

pytorch_model.bin: 100%
 982M/982M [00:12<00:00, 80.7MB/s]
model.safetensors:  27%
 268M/982M [00:04<00:09, 72.9MB/s]
tokenizer_config.json: 100%
 241/241 [00:00<00:00, 26.2kB/s]
vocab.json: 
 798k/? [00:00<00:00, 31.5MB/s]
merges.txt: 
 456k/? [00:00<00:00, 29.5MB/s]
tokenizer.json: 
 1.36M/? [00:00<00:00, 48.6MB/s]
special_tokens_map.json: 100%
 120/120 [00:00<00:00, 5.26kB/s]
preprocessor_config.json: 100%
 228/228 [00:00<00:00, 5.75kB/s]

Device set to use cpu
The attention mask is not set and cannot be inferred from input because pad token is same as eos token. As a consequence, you may observe unexpected behavior. Please pass your input's `attention_mask` to obtain reliable results.
We strongly recommend passing in an `attention_mask` since your input_ids may be padded. See https://huggingface.co/docs/transformers/troubleshooting#incorrect-output-when-padding-tokens-arent-masked.
You may ignore this warning if your `pad_token_id` (50256) is identical to the `bos_token_id` (50256), `eos_token_id` (50256), or the `sep_token_id` (None), and your input is not padded.

[{'generated_text': 'a small dog and a large dog are standing together '}]
```

La leyenda es "a small dog and a large dog are standing together" (un perro pequeño y un perro grande juntos). Solo la veo acertada a medias: es verdad que hay dos perros, uno más pequeño que otro, pero se olvida por completo de los dos gatos, que ocupan la mitad de la imagen. Es curioso porque DETR sí los detectó sin problema. Además "standing" tampoco es exacto, ya que los animales están sentados o tumbados. Da una idea general de la foto pero se queda corta como descripción.

## 5. Generación de imágenes

Servicio utilizado: **Gemini (versión 4 Hydrogen)**.

Prompt:

```
quiero que generes esto:

Fotografía realista de un gato naranja con gafas de sol tocando la guitarra en un escenario al atardecer en la playa de Las Teresitas, con un cartel detrás que diga ‘PE102’
```

![Imagen generada con Gemini](imagenes/05-generacion/imagen-generada.png)

El resultado me parece muy satisfactorio. Cumple con todo lo que pedí: el gato naranja con gafas de sol, la guitarra, el escenario y el atardecer, y la playa se parece bastante a Las Teresitas, con la arena dorada, la montaña y las casas de San Andrés al fondo. Lo que más me sorprendió es que el cartel pone "PE102" sin errores, porque el texto suele ser lo que peor hacen estos generadores.

Aun así tiene algunos fallos. Añadió cosas que no pedí, como el chaleco vaquero y el texto "PLAYA DE LAS TERESITAS - TENERIFE" en el cartel (aunque bien escrito). Además el gato sujeta la guitarra con las patas y está sentado en un taburete como una persona, así que en realidad no podría tocarla. Es el típico problema de las IA con las manos, solo que aquí son patas.

## 6. Texto a texto con LLM

MPT-7B necesita unos 13 GB de memoria y no cabe en Colab gratis, así que usé otro chatbot como permite el enunciado: **Claude Sonnet 5.5** (esfuerzo medio). Hice la pregunta simple y el párrafo, los dos sobre temas de la asignatura.

### Pregunta simple

```
¿Cuál es la diferencia entre aprendizaje supervisado y no supervisado?
```

> La diferencia clave está en si los datos de entrenamiento incluyen la respuesta correcta o no.
>
> El aprendizaje supervisado trabaja con datos etiquetados: cada ejemplo trae su entrada (X) y la salida esperada (y). El modelo aprende la relación entre ambas para poder predecir la etiqueta de datos nuevos. Los problemas típicos son la clasificación (por ejemplo, detectar si un correo es spam o no) y la regresión (por ejemplo, predecir el precio de una vivienda). Algunos algoritmos habituales son la regresión lineal y logística, los árboles de decisión, las SVM, k-NN y las redes neuronales. Se evalúa comparando directamente la predicción con la etiqueta real, mediante métricas como la exactitud (accuracy), la F1 o el error cuadrático medio.
>
> El aprendizaje no supervisado trabaja con datos sin etiquetar: solo hay entradas (X) y ninguna salida esperada. El modelo busca por sí mismo estructura o patrones ocultos en los datos. Los problemas típicos son el clustering (por ejemplo, segmentar clientes según su comportamiento), la reducción de dimensionalidad (PCA), la detección de anomalías y las reglas de asociación. Algunos algoritmos habituales son k-means, el clustering jerárquico, DBSCAN, PCA y los autoencoders. Su evaluación es más difícil, porque no existe una respuesta correcta con la que comparar, y se recurre a métricas como el coeficiente de silueta o a la inspección humana de los resultados.
>
> En resumen, el aprendizaje supervisado persigue predecir una salida conocida a partir de ejemplos etiquetados, mientras que el no supervisado persigue descubrir la estructura interna de datos sin etiquetas.
>
> Existe además un punto intermedio, el aprendizaje semisupervisado, que combina pocos datos etiquetados con muchos sin etiquetar, y un paradigma distinto, el aprendizaje por refuerzo, en el que un agente aprende por recompensas al interactuar con un entorno.

La respuesta es correcta y coincide con lo que hemos visto en clase: la diferencia está en si los datos tienen etiqueta o no, con ejemplos de problemas, algoritmos y métricas de cada tipo. No encontré ningún error ni nada inventado. Lo único que le pondría es que para una pregunta "simple" se extiende bastante, aunque la primera frase ya da la respuesta y el resto la amplía bien. También añade el semisupervisado y el aprendizaje por refuerzo sin que se lo pidiera, pero aporta contexto.

### Párrafo

```
Escribe un párrafo destacando la importancia de los modelos preentrenados en inteligencia artificial.
```

> Los modelos preentrenados se han convertido en una pieza fundamental de la inteligencia artificial actual porque permiten aprovechar el conocimiento que un modelo ya ha adquirido al entrenarse con enormes volúmenes de datos, en lugar de partir de cero en cada nueva tarea. Gracias a técnicas como el aprendizaje por transferencia y el ajuste fino (fine-tuning), un modelo entrenado previamente en una tarea general, como reconocer imágenes o comprender el lenguaje natural, puede adaptarse a un problema concreto con muchos menos datos etiquetados, menos tiempo de cómputo y menor coste energético. Esto democratiza el acceso a la IA, ya que equipos y organizaciones sin grandes infraestructuras pueden desarrollar soluciones de alto rendimiento, y además suele mejorar la precisión y la capacidad de generalización de los sistemas. Ejemplos como BERT y los modelos de lenguaje de gran tamaño en el procesamiento del lenguaje natural, o ResNet y los transformers de visión en el análisis de imágenes, demuestran que reutilizar representaciones aprendidas se ha vuelto el estándar para acelerar la investigación y el desarrollo de aplicaciones reales. No obstante, su uso también exige atención a los sesgos heredados de los datos originales y al impacto ambiental de su entrenamiento inicial.

El párrafo está bien escrito y es correcto. Explica la idea principal (reutilizar lo aprendido en vez de entrenar desde cero) y menciona el fine-tuning, igual que la introducción del cuaderno. Los ejemplos que da encajan con lo que he usado en esta práctica: SaBERT y nlptown están basados en BERT, y DETR usa ResNet-50 como base. Me gusta que al final mencione también los inconvenientes (sesgos e impacto ambiental), lo que lo hace más equilibrado.
