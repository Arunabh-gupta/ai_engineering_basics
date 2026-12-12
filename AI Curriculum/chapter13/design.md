Make two tables

request
 - id
 - doc_id
 - status = PENDING | COMPLETED | FAILED | PARTIAL
 - created_at
 - updated_at

analysis_record
 - id
 - summary
 - classification_category
 - classification_confidence
 - keywords : list[str]
 - entities : list[str]

errors
 - id
 - message
 - operation
  