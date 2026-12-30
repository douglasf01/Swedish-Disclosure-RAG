# The vector database and the graph database, when the settings choose them. Both are
# hosted outside Google Cloud, so all that lives here is where they are and their secrets.
#
# Terraform creates each secret empty. Its value is added by hand, so it never enters the
# Terraform state:
#
#   printf '%s' "$KEY" | gcloud secrets versions add disclosures-qdrant-api-key --data-file=-
#   printf '%s' "$PASSWORD" | gcloud secrets versions add disclosures-neo4j-password --data-file=-
locals {
  store_env = merge(
    var.vector_store == "qdrant" ? { QDRANT_URL = var.qdrant_url } : {},
    var.graph_store == "neo4j" ? { NEO4J_URI = var.neo4j_uri, NEO4J_USER = var.neo4j_user } : {},
  )
  # Environment variable => name of the secret that holds it.
  store_secrets = merge(
    var.vector_store == "qdrant" ? { QDRANT_API_KEY = "${local.name}-qdrant-api-key" } : {},
    var.graph_store == "neo4j" ? { NEO4J_PASSWORD = "${local.name}-neo4j-password" } : {},
  )
  # The web service reads both stores. The ingestion job writes to them.
  store_readers = {
    runtime = google_service_account.runtime.member
    ingest  = google_service_account.ingest.member
  }
}

resource "google_secret_manager_secret" "store" {
  for_each  = local.store_secrets
  secret_id = each.value
  replication {
    auto {}
  }
  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret_iam_member" "store" {
  for_each = {
    for pair in setproduct(keys(local.store_secrets), keys(local.store_readers)) :
    "${pair[0]}-${pair[1]}" => { secret = pair[0], reader = pair[1] }
  }
  secret_id = google_secret_manager_secret.store[each.value.secret].id
  role      = "roles/secretmanager.secretAccessor"
  member    = local.store_readers[each.value.reader]
}
