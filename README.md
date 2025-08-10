# Menorca Beach Occupancy – v0.3.0 (Render-ready)

Incluye API con recomendación, extracción de imágenes desde páginas HTML, ROI preconfigurada y fuentes reales (Visiona + agregadores).

## Despliegue rápido en Render
1) Sube este proyecto a un repo en GitHub.
2) Render → New Web Service → conecta tu repo.
3) Render detectará el Dockerfile y usará docker build.
4) Al terminar, tendrás una URL pública (https://...onrender.com).

### Probar
- `/sources`
- `/occupancy?source_id=son_bou&return_debug_image=true`

## Integra en tu GPT (Actions)
Importa un OpenAPI mínimo con `servers.url` apuntando a tu dominio público.
