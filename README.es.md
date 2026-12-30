# Offlined Sea 3D Models

[English](README.md) · **Español**

![Offlined Sea 3D Models: pecios, arrecifes y fuentes hidrotermales a escala real — el Titanic, el Bismarck, el Prestige, el Lusitania, el Andrea Doria y el Yamato](docs/social-preview.png)

**Modelos 3D abiertos de lo que hay en el fondo del mar —pecios, aviones hundidos, arrecifes, yacimientos
submarinos—, cada uno unido a su artículo de Wikipedia y colocado donde está de verdad, a su tamaño real.**

Un proyecto de [Offlined](https://www.offlined.org), la biblioteca sin conexión con Wikipedia, mapas y el
fondo marino de todo el planeta. En el *Wiki Submarino* de Offlined sobrevuelas el fondo de GEBCO, bajas a un
sitio y lees su artículo; con estos modelos además **verás el pecio ahí tendido**: el Titanic partido en dos a
3.800 m, el Thistlegorm con su carga a 30 m, un U-Boot en el fondo del mar del Norte; y, con un botón, el barco
tal como era flotando justo encima de su pecio, para compararlos.

**[▶ Explora el catálogo en 3D](https://aruvaro-chulvi.github.io/OfflinedSea3DModels/)**: busca cualquier pecio, míralo junto a un
buzo para hacerte una idea del tamaño, abre su artículo de Wikipedia y descarga su modelo genérico como punto de partida
para hacer uno mejor.

## Qué hay aquí

| | |
|---|---|
| [`catalog/catalog.json`](catalog/catalog.json) | **4.562 cosas bajo el mar con artículo en Wikipedia** (en al menos uno de 10 idiomas), con su id de Wikidata, posición, profundidad de GEBCO, tamaño, fechas y familia. Se genera solo a partir de Wikidata + GEBCO. |
| [`models/`](models/) | Los modelos 3D, una carpeta por id de Wikidata. Modelos propios por ahora: **[RMS Titanic](models/item/Q25173/)**, **[Prestige](models/item/Q1977186/)**, **[Bismarck](models/item/Q150857/)**, **[RMS Lusitania](models/item/Q187425/)**, **[SS Andrea Doria](models/item/Q493798/)**, **[Yamato](models/item/Q215010/)**, **[HMHS Britannic](models/item/Q215692/)**, **[Musashi](models/item/Q1127368/)**, **[HMS Hood](models/item/Q220239/)**, el navío **[Mars](models/item/Q31357/)** (1564) el **[Endurance](models/item/Q911858/)** de Shackleton (barcos de madera, hechos con `tools/sailkit.py`), el avión de línea **[Kaleva](models/item/Q1464299/)** (un Ju 52 de 1940, hecho con `tools/airkit.py`) el submarino **[USS Scorpion](models/item/Q1757204/)** y el bombardero **[B-17 «Black Jack»](models/item/L1/)** (una ficha propia del catálogo: no tiene artículo en Wikipedia) y el carguero del mar Rojo **[SS Thistlegorm](models/item/Q32276/)**, con sus camiones, motos y locomotoras, y el transatlántico italiano **[SS Umbria](models/item/Q2478173/)**, hundido con sus bombas frente a Port Sudán, y el vapor de pasajeros **[SS Yongala](models/item/Q1424289/)** en la Gran Barrera de Coral, y los dos barcos de una misma batalla frente a Australia Occidental, el crucero **[HMAS Sydney](models/item/Q1031986/)** y el corsario **[Kormoran](models/item/Q708046/)**, a 2.500 m; después pecios de todo el mundo — **[Fujikawa Maru](models/item/Q1473175/)**, **[USAT Liberty](models/item/Q2468064/)**, **[MS Antilla](models/item/Q576959/)**, **[Giannis D](models/item/Q20181784/)**, **[SS Carnatic](models/item/Q1043906/)**, **[MS Mikhail Lermontov](models/item/Q1143472/)**, **[RMS Empress of Ireland](models/item/Q1339472/)**, **[RMS Rhone](models/item/Q1664018/)**, **[MV Bianca C](models/item/Q3273207/)**, **[MS Zenobia](models/item/Q2603065/)**, **[Breadalbane](models/item/Q4959197/)**, **[HMS Investigator](models/item/Q1564906/)**, **[HMS Hermes](models/item/Q596282/)**, **[USS Saratoga](models/item/Q852981/)**, **[USS Oriskany](models/item/Q562053/)**, **[HMS Prince of Wales](models/item/Q724919/)**, **[Nagato](models/item/Q1291512/)**, **[SMS Markgraf](models/item/Q481485/)**, **[SMS Szent István](models/item/Q642429/)**, **[Admiral Graf Spee](models/item/Q154115/)**, **[USS Monitor](models/item/Q857891/)**, **[USS Grunion](models/item/Q6147254/)**, **[HMS Royal Oak](models/item/Q620472/)**, **[SMS Kronprinz Wilhelm](models/item/Q470400/)**, **[HMS Hampshire](models/item/Q1060785/)**, **[Blücher](models/item/Q161346/)**, **[Scharnhorst](models/item/Q155222/)**, **[K-278 Komsomolets](models/item/Q499298/)**, **[MV Wilhelm Gustloff](models/item/Q155014/)**, **[Vrouw Maria](models/item/Q54887/)**, **[Kronan](models/item/Q1789811/)**, **[HMS Ark Royal](models/item/Q1333909/)**, **[Armenia](models/item/Q683174/)**, **[Maldive Victory](models/item/Q1255918/)**, **[Shinkoku Maru](models/item/Q2279126/)**, **[Kaga](models/item/Q726146/)**, **[USS Yorktown](models/item/Q311245/)**, **[USS Hornet](models/item/Q838125/)**, **[USS Indianapolis](models/item/Q600180/)**, **[USS Johnston](models/item/Q5229080/)**, **[Rainbow Warrior](models/item/Q627265/)**, **[U-352](models/item/Q32804/)**, **[USS Spiegel Grove](models/item/Q7874298/)**, **[USS Kittiwake](models/item/Q7870825/)**, **[SMS Scharnhorst](models/item/Q533999/)**, **[San José](models/item/Q5874775/)**, **[RMS Carpathia](models/item/Q504096/)**, **[SS Mendi](models/item/Q1920341/)**, **[RMS Lancastria](models/item/Q701654/)**, **[MV Goya](models/item/Q700168/)**, **[SS General von Steuben](models/item/Q703586/)**, **[SS Gairsoppa](models/item/Q1041233/)**, **[SS Baron Gautsch](models/item/Q686128/)**, **[MV Salem Express](models/item/Q1417751/)**, **[Hilma Hooker](models/item/Q1618842/)**, **[SS City of Cairo](models/item/Q1094070/)**, **[AHS Centaur](models/item/Q686392/)**, **[SS Sirio](models/item/Q654430/)**, **[HMS Victoria](models/item/Q1502183/)**, **[Prinz Eugen](models/item/Q155430/)**, **[Yamashiro](models/item/Q598221/)**, **[USS Juneau (CL-52)](models/item/Q2003934/)**, **[USS Atlanta (CL-51)](models/item/Q281442/)**, **[USS Lexington (CV-2)](models/item/Q838148/)**, **[Akagi](models/item/Q320967/)**, **[USS Thresher (SSN-593)](models/item/Q2164015/)**, **[ARA San Juan](models/item/Q5653859/)**, **[U-85](models/item/Q571310/)**, **[HMS Victory (1737)](models/item/Q839283/)**, **[Queen Anne's Revenge](models/item/Q247567/)** — y lugares que no son pecios: los pueblos y puertos sumergidos de **[Pavlopetri](models/item/Q966038/)**, **[Baia](models/item/Q290097/)**, **[Thonis-Heracleion](models/item/Q1607758/)**, **[Canopo](models/item/Q1145180/)**, **[Antirrodos](models/item/Q583052/)**, el **[Faro de Alejandría](models/item/Q43244/)** derrumbado, **[Port Royal](models/item/Q685357/)**, **[Atlit Yam](models/item/Q2896085/)** y **[Bouldnor Cliff](models/item/Q4949619/)**; los hábitats submarinos **[Aquarius](models/item/Q623183/)** y el **[Conshelf II](models/item/Q3408831/)** de Cousteau, el **[Museo Militar Submarino de Áqaba](models/item/L2/)**; los agujeros azules de **[Belice](models/item/Q86486/)**, **[Dean's](models/item/Q1181185/)** y **[Dahab](models/item/Q885734/)** (hoyos en el fondo en los que se puede bajar: `hole` en meta.json) y los volcanes **[Kolumbo](models/item/Q1513696/)** y **[Kick 'em Jenny](models/item/Q1740807/)**, los campos hidrotermales **[Lost City](models/item/Q521459/)** y **[Loki's Castle](models/item/Q6668666/)**, los montículos de coral **[Darwin Mounds](models/item/Q632738/)** y dos arrecifes hechos de lo que tiramos, **[Osborne Reef](models/item/Q1272680/)** (neumáticos) y **[Redbird Reef](models/item/Q2136142/)** (vagones de metro), el cargamento romano de columnas de mármol de **[Mahdia](models/item/Q3589083/)** y el yacimiento del **[pecio de Anticitera](models/item/Q2616711/)**: los pecios tal como están hoy y los barcos como eran. Añadidos en diciembre de 2026: **[HMS Terror](models/item/Q141667/)**, **[HMS Erebus](models/item/Q512615/)**, **[Gribshunden](models/item/Q20819337/)**, **[el barco griego de hacia el 400 a. C. del mar Negro](models/item/L5/)**, **[I-400](models/item/Q9295685/)**, **[USS Samuel B. Roberts](models/item/Q787851/)**, **[Graf Zeppelin](models/item/Q156962/)**, **[USNS Vandenberg](models/item/Q2468048/)**, **[MT Haven](models/item/Q959696/)**, **[SS President Coolidge](models/item/Q7394233/)**, **[el hidroavión E13A «Jake» de Koror](models/item/L3/)**, **[el Boeing 747 de Baréin](models/item/L4/)**. **125 modelos en total.** |
| [`model_sources/`](model_sources/) | Modelos hechos por código (Python + [`tools/meshkit.py`](tools/meshkit.py)): se ejecuta el script y sale el `.glb`. Los barcos comparten sus piezas (casco, cubiertas, ojos de buey, ventanas, botes en sus pescantes, ejes de hélice con sus arbotantes…) a través de [`tools/shipkit.py`](tools/shipkit.py): un arreglo ahí llega a todos. |
| [`docs/MODEL_SPEC.es.md`](docs/MODEL_SPEC.es.md) | Las reglas que sigue cada modelo (glTF `.glb`, metros, ejes, origen, límites, `meta.json`). |
| [`generator/`](generator/) | El generador de pecios genéricos (JavaScript, three.js): cualquier elemento del catálogo → un modelo a tamaño real, con pintura, óxido y sedimento. Offlined usa el mismo archivo. |
| [`site/`](site/) | La página del catálogo que se publica en GitHub Pages. |
| [`tools/`](tools/) | Generador del catálogo, lector de profundidades GEBCO, los comprobadores que se ejecutan en cada *pull request* ([`validate.py`](tools/validate.py) y [`geomcheck.py`](tools/geomcheck.py): nada flota, ninguna calcomanía se despega) y [`fixkit.py`](tools/fixkit.py), por el que pasa cada modelo hecho aquí. |

### El catálogo en cifras

| Familia | Elementos |
|---|---:|
| Submarinos | 1.207 |
| Otros barcos | 1.095 |
| Buques de guerra | 911 |
| Veleros | 270 |
| Vapores | 253 |
| Aviones | 214 |
| Transatlánticos y ferris | 202 |
| Cargueros | 186 |
| Portaaviones | 79 |
| Arrecifes | 67 |
| Petroleros | 44 |
| Pesqueros | 11 |
| Fuentes hidrotermales | 5 |
| Yacimientos y estatuas | 16 |
| Museos submarinos | 2 |

Artículos por idioma: English 4.308 · Français 2.401 · Deutsch 2.069 · Русский 1.272 · العربية 1.083 · Español 1.043 · Italiano 1.021 · Português 1.013 · 中文 863 · हिन्दी 10.

**2.178** pertenecen a una clase de barco conocida, así que un solo modelo de clase sirve para muchos: solo el U-Boot tipo VIIC, **338** pecios.

Aún no están: los pecios de lagos (la malla de GEBCO trata los lagos como tierra) y los sitios cuya ficha de Wikidata no tiene coordenadas.

## Cómo consigue cada pecio su modelo

Nadie puede modelar a mano 4.562 objetos, así que cada pecio recibe el mejor modelo que haya, en este orden:

1. **Su propio modelo** — `models/item/<id>/` — hecho por alguien para ese pecio.
2. **El de su clase** — `models/class/<id>/` — un modelo para todos los barcos del mismo diseño (todos los
   U-Boot tipo VII, todos los Liberty…).
3. **El de su modelo de avión** — `models/vehicle/<id>/` — para los aviones hundidos.
4. **Un modelo genérico** dibujado por código según su familia y su eslora y manga reales (transatlántico,
   buque de guerra, submarino, carguero, petrolero, velero, avión…), tendido en el fondo, escorado, medio
   enterrado y oxidado; siempre el mismo para el mismo pecio. Los arrecifes, fuentes hidrotermales, yacimientos
   y museos submarinos reciben una parcela representativa.

Así el fondo está lleno desde el primer día y mejora con cada aportación.

## Colaborar

Puedes ayudar **sin saber nada de 3D**: corregir una posición, una profundidad o un rumbo, o avisar de algo que
en realidad no está bajo el mar. Y si modelas, un solo modelo de clase puede servir para decenas de pecios.
También se puede mejorar un modelo que ya existe (un Titanic mejor, por ejemplo) con un *pull request*.

- **¿No usas git?** Abre un aviso [*Enviar un modelo*](https://github.com/Aruvaro-Chulvi/OfflinedSea3DModels/issues/new/choose) y adjunta tu archivo.
- **¿Empiezas ahora?** [CONTRIBUTING.es.md](CONTRIBUTING.es.md) cuenta los pasos, qué hace bueno a un modelo y qué herramientas hay para cada tipo de barco, avión o lugar.
- **¿Dudas técnicas?** Medidas, interiores, nombres y cómo decir lo que no es exacto: [docs/MODEL_SPEC.es.md](docs/MODEL_SPEC.es.md).

Cada aportación pasa por la comprobación automática, la revisión de quien mantiene el proyecto en el visor y, solo
después, una versión publicada: Offlined no descarga nada que no se haya publicado ahí. Mira [CONTRIBUTING.es.md](CONTRIBUTING.es.md#cómo-se-revisan-las-aportaciones).

## Licencias

- **Modelos:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.es) (o [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/deed.es) si el autor lo prefiere): libres para cualquier uso, también comercial, citando a sus autores.
- **Catálogo y `meta.json`:** [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/deed.es).
- **Código:** [MIT](LICENSE).

Detalles, fuentes y cómo citar: [NOTICE.md](NOTICE.md).

Datos: [Wikidata](https://www.wikidata.org) (CC0) · [GEBCO Grid](https://www.gebco.net) (GEBCO Compilation Group).

## Parte del ecosistema Offlined

Offlined es una app de escritorio que se nutre de varios repositorios abiertos; la [página del ecosistema](https://www.offlined.org/es/ecosistema/) muestra cómo encajan.

- [Offlined](https://github.com/Aruvaro-Chulvi/OFFLINED) — la propia app de escritorio (README y avisos de problemas).
- [Offlined Addons](https://github.com/Aruvaro-Chulvi/OfflinedAddons) — addons y su SDK, para el menú **Addons** de la app.
- [Offlined Guided Tours](https://github.com/Aruvaro-Chulvi/OfflinedTours) — tours guiados para **Mapas 3D en vuelo**.
- [Offlined Landmarks 3D](https://github.com/Aruvaro-Chulvi/OfflinedLandmarks3D) — monumentos en 3D para **Mapas 3D en vuelo**.
- [Offlined Sea 3D Models](https://github.com/Aruvaro-Chulvi/OfflinedSea3DModels) (este repositorio) — pecios y arrecifes en 3D para **Wiki Submarino**.
- [Offlined Sea Charts](https://github.com/Aruvaro-Chulvi/OfflinedSeaCharts) — faros, boyas y balizas de OpenStreetMap para **Mares y Océanos**.
- [Offlined Seafloor](https://github.com/Aruvaro-Chulvi/OfflinedSeafloor) — relieve del fondo marino de GEBCO para **Mares y Océanos**.
- [WikiClassroom](https://github.com/Aruvaro-Chulvi/OfflinedWikiClassroom) — cursos escolares interactivos para **WikiAula**.
- [WikiTrees](https://github.com/Aruvaro-Chulvi/OfflinedWikiTrees) — árboles de temas de Wikipedia para **WikiÁrboles**.
- [offlined.org](https://www.offlined.org/) — la web: descargas, guías y novedades.
