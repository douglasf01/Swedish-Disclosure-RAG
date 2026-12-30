variable "project_id" {
  description = "GCP project id"
  type        = string
}

variable "region" {
  description = "Region for Cloud Run, the bucket and the image repository"
  type        = string
  default     = "europe-north1"
}

variable "vertex_location" {
  description = "Vertex AI location for model calls"
  type        = string
  default     = "global"
}

variable "llm_model" {
  description = "Gemini model id"
  type        = string
  default     = "gemini-3.5-flash-lite"
}

variable "daily_question_cap" {
  description = "Most questions the public endpoint answers per day"
  type        = number
  default     = 50
}

variable "github_repo" {
  description = "GitHub repository allowed to deploy, as owner/name. Empty disables keyless deploys."
  type        = string
  default     = ""
}

variable "billing_account" {
  description = "Billing account id for the budget alert. Empty skips the budget."
  type        = string
  default     = ""
}

variable "monthly_budget" {
  description = "Monthly budget in the billing account's currency, with e-mail alerts at 50, 90 and 100 percent"
  type        = number
  default     = 100
}

variable "scheduler_region" {
  description = "Cloud Scheduler region (not every Cloud Run region has Scheduler)"
  type        = string
  default     = "europe-west1"
}

variable "specialists" {
  description = "The sources the assistant may read, comma-separated. Add graph for the knowledge graph."
  type        = string
  default     = "press,reports,insider"
}

variable "vector_store" {
  description = "Where the passages are searched: files (in the service's memory) or qdrant"
  type        = string
  default     = "files"
  validation {
    condition     = contains(["files", "qdrant"], var.vector_store)
    error_message = "vector_store must be files or qdrant."
  }
}

variable "qdrant_url" {
  description = "Address of the Qdrant cluster, for vector_store = qdrant"
  type        = string
  default     = ""
}

variable "graph_store" {
  description = "Where the knowledge graph is queried: files (in the service's memory) or neo4j"
  type        = string
  default     = "files"
  validation {
    condition     = contains(["files", "neo4j"], var.graph_store)
    error_message = "graph_store must be files or neo4j."
  }
}

variable "neo4j_uri" {
  description = "Address of the Neo4j database, for graph_store = neo4j, e.g. neo4j+s://xxxx.databases.neo4j.io"
  type        = string
  default     = ""
}

variable "neo4j_user" {
  description = "User name for the Neo4j database"
  type        = string
  default     = "neo4j"
}
