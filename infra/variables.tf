variable "aiven_api_token" {
  type        = string
  sensitive   = true
  description = "Aiven API token. Generate one at https://console.aiven.io/account/tokens."
}

variable "aiven_project" {
  type        = string
  description = "Aiven project name where the service will be created."
}

variable "service_prefix" {
  type        = string
  default     = "semantic-router"
  description = "Prefix for the Valkey service name."
}

variable "cloud_name" {
  type        = string
  default     = "do-nyc"
  description = "Aiven cloud where the service will be deployed (e.g. do-nyc, aws-us-east-1, google-europe-west1)."
}

variable "valkey_plan" {
  type        = string
  default     = "developer"
  description = "Service plan for Valkey. See https://aiven.io/pricing for options."
}
