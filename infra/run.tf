# Two identities, so that the public service can read data but never change it.
#
#   runtime   the web service: calls Vertex AI, reads the bucket, queries the warehouse
#   ingest    the daily job: writes the bucket, replaces the warehouse table, and restarts
#             the web service so that it loads the new indexes
resource "google_service_account" "runtime" {
  account_id   = "${local.name}-runtime"
  display_name = "Disclosure assistant runtime"
  depends_on   = [google_project_service.apis]
}

resource "google_service_account" "ingest" {
  account_id   = "${local.name}-ingest"
  display_name = "Disclosure assistant ingestion job"
  depends_on   = [google_project_service.apis]
}

resource "google_project_iam_member" "runtime_vertex" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = google_service_account.runtime.member
}

resource "google_storage_bucket_iam_member" "runtime_data" {
  bucket = google_storage_bucket.data.name
  role   = "roles/storage.objectViewer"
  member = google_service_account.runtime.member
}

resource "google_storage_bucket_iam_member" "ingest_data" {
  bucket = google_storage_bucket.data.name
  role   = "roles/storage.objectAdmin"
  member = google_service_account.ingest.member
}

resource "google_cloud_run_v2_service" "api" {
  name                = "${local.name}-api"
  location            = var.region
  ingress             = "INGRESS_TRAFFIC_ALL"
  deletion_protection = false

  template {
    service_account                  = google_service_account.runtime.email
    max_instance_request_concurrency = 8
    timeout                          = "120s"

    scaling {
      min_instance_count = 1 # one instance stays warm, so no visitor waits for a cold start (set to 0 to scale to zero)
      max_instance_count = 1 # caps spend and makes the in-memory rate limit a real ceiling
    }

    containers {
      image = local.placeholder_service
      ports {
        container_port = 8080
      }
      resources {
        limits = {
          cpu    = "1"
          memory = "4Gi" # the embedding model and both indexes in memory take about 1.7 GiB (less with vector_store = qdrant)
        }
        cpu_idle          = true # bill CPU only while handling requests
        startup_cpu_boost = true
      }
      dynamic "env" {
        for_each = merge(local.env, local.store_env)
        content {
          name  = env.key
          value = env.value
        }
      }
      dynamic "env" {
        for_each = local.store_secrets
        content {
          name = env.key
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.store[env.key].secret_id
              version = "latest"
            }
          }
        }
      }
    }
  }

  lifecycle {
    # The image is set by each deploy, the label by each restart from the ingestion job.
    ignore_changes = [
      template[0].containers[0].image,
      template[0].labels,
      client,
      client_version,
    ]
  }
  depends_on = [google_project_service.apis]
}

resource "google_cloud_run_v2_service_iam_member" "public" {
  name     = google_cloud_run_v2_service.api.name
  location = var.region
  role     = "roles/run.invoker"
  member   = "allUsers"
}

resource "google_cloud_run_v2_job" "ingest" {
  name                = "${local.name}-ingest"
  location            = var.region
  deletion_protection = false

  template {
    template {
      service_account = google_service_account.ingest.email
      timeout         = "3600s"
      max_retries     = 1

      containers {
        image   = local.placeholder_job
        command = ["python", "-m", "disclosures.job"]
        resources {
          limits = {
            cpu    = "2"
            memory = "4Gi" # a backfill of the reports index peaked at 2.7 GiB
          }
        }
        dynamic "env" {
          for_each = merge(local.env, local.store_env)
          content {
            name  = env.key
            value = env.value
          }
        }
        dynamic "env" {
          for_each = local.store_secrets
          content {
            name = env.key
            value_source {
              secret_key_ref {
                secret  = google_secret_manager_secret.store[env.key].secret_id
                version = "latest"
              }
            }
          }
        }
        env {
          name  = "API_SERVICE" # restarted when the indexes change
          value = google_cloud_run_v2_service.api.id
        }
      }
    }
  }

  lifecycle {
    ignore_changes = [template[0].template[0].containers[0].image, client, client_version]
  }
  depends_on = [google_project_service.apis]
}

# Each instance of the web service loads the indexes only when it starts, so the job starts
# a new revision after publishing new ones. Changing a service means acting as the identity
# it runs as, hence the second grant. Both are limited to this service and its identity.
resource "google_cloud_run_v2_service_iam_member" "ingest_restarts_api" {
  name     = google_cloud_run_v2_service.api.name
  location = var.region
  role     = "roles/run.developer"
  member   = google_service_account.ingest.member
}

resource "google_service_account_iam_member" "ingest_acts_as_runtime" {
  service_account_id = google_service_account.runtime.name
  role               = "roles/iam.serviceAccountUser"
  member             = google_service_account.ingest.member
}

# Cloud Run only makes a new revision for a caller that may read the revision's image.
resource "google_artifact_registry_repository_iam_member" "ingest_reads_image" {
  repository = google_artifact_registry_repository.app.name
  location   = var.region
  role       = "roles/artifactregistry.reader"
  member     = google_service_account.ingest.member
}

# Runs the ingestion job twice every weekday, after the morning and evening release peaks.
resource "google_service_account" "scheduler" {
  account_id   = "${local.name}-scheduler"
  display_name = "Triggers the ingestion job"
  depends_on   = [google_project_service.apis]
}

resource "google_cloud_run_v2_job_iam_member" "scheduler" {
  name     = google_cloud_run_v2_job.ingest.name
  location = var.region
  role     = "roles/run.invoker"
  member   = google_service_account.scheduler.member
}

resource "google_cloud_scheduler_job" "ingest" {
  name      = "${local.name}-ingest"
  region    = var.scheduler_region
  schedule  = "30 9,19 * * 1-5"
  time_zone = "Europe/Stockholm"

  http_target {
    http_method = "POST"
    uri         = "https://run.googleapis.com/v2/projects/${var.project_id}/locations/${var.region}/jobs/${google_cloud_run_v2_job.ingest.name}:run"
    oauth_token {
      service_account_email = google_service_account.scheduler.email
    }
  }
  depends_on = [google_project_service.apis]
}
