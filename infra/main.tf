terraform {
  required_version = ">= 1.6"
  required_providers {
    aiven = {
      source  = "aiven/aiven"
      version = "~> 4.0"
    }
  }
}

provider "aiven" {
  api_token = var.aiven_api_token
}

# Aiven for Valkey — holds the intent exemplars and the Valkey Search HNSW
# vector index the router queries on every request. This single service is the
# whole data plane: there is no separate vector database to run.
resource "aiven_valkey" "valkey" {
  project      = var.aiven_project
  service_name = "${var.service_prefix}-valkey"
  cloud_name   = var.cloud_name
  plan         = var.valkey_plan

  valkey_user_config {
    # Valkey Search (the FT.* command family) ships as a module on Aiven for
    # Valkey. Surfacing it here keeps the index/KNN queries the demo relies on
    # available out of the box.
    valkey_number_of_databases = 16
  }
}
