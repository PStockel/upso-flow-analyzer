variable "resource_group_location" {
  type        = string
  default     = "North Europe"
  description = "Location for all resources."
}

variable "location_suffix" {
  type        = string
  default     = "northeu"
  description = "location-suffix"
}

variable "environment" {
  type        = string
  description = "The name of the new environment "
  default     = "dev"
}

variable "git_repo" {
  type        = string
  description = "The Git repository name"
  default     = "upso-flow-analyzer"
}

variable "storage_account_name" {
  type        = string
  description = "The name of the storage account."
  default     = "stiotdatadevnortheu"
}

variable "storage_account_rg_name" {
  type        = string
  description = "The name of the storage account resource group."
  default     = "rg-iot-dev-northeu"
}

variable "iot_data_storage_account_container_name" {
  type        = string
  description = "The name of the storage account container containing input data."
  default     = "iothub"
}

