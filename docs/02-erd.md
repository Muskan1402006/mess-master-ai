
# Mess Master AI — ER Diagram

## 1. DATASETS
- dataset_id (PK)
- dataset_name
- source_url
- license
- created_at

## 2. IMAGES
- image_id (PK)
- dataset_id (FK)
- file_name
- image_path
- created_at

## 3. FOOD_CLASSES
- class_id (PK)
- class_name
- description

## 4. ANNOTATIONS
- annotation_id (PK)
- image_id (FK)
- class_id (FK)
- x_center
- y_center
- width
- height

## 5. MODEL_VERSIONS
- model_id (PK)
- model_name
- version
- weights_path
- trained_at

## 6. DETECTIONS
- detection_id (PK)
- image_id (FK)
- class_id (FK)
- model_id (FK)
- confidence
- x_center
- y_center
- width
- height
- detected_at

## 7. WASTE_ASSESSMENTS
- assessment_id (PK)
- image_id (FK)
- model_id (FK)
- waste_category
- estimated_waste
- created_at

## Relationships

```mermaid
erDiagram
    DATASETS ||--o{ IMAGES : contains
    IMAGES ||--o{ ANNOTATIONS : has
    FOOD_CLASSES ||--o{ ANNOTATIONS : labels
    IMAGES ||--o{ DETECTIONS : receives
    FOOD_CLASSES ||--o{ DETECTIONS : identifies
    MODEL_VERSIONS ||--o{ DETECTIONS : produces
    IMAGES ||--o{ WASTE_ASSESSMENTS : assessed_in
    MODEL_VERSIONS ||--o{ WASTE_ASSESSMENTS : supports
```
