data "azurerm_storage_account" "dagster_logs" {
  resource_group_name = "rg-dagster-${var.environment}-northeu"
  name                = substr("strofmdagster${var.environment}northeuw", 0, 24)
}

resource "azurerm_role_assignment" "dagster_logs" {
  principal_id         = module.aks_workload_identity.managed_identity_principal_id
  role_definition_name = "Storage Blob Data Contributor"
  scope                = data.azurerm_storage_account.dagster_logs.id
}


data "azurerm_storage_account" "iot" {
  resource_group_name = var.storage_account_rg_name
  name                = var.storage_account_name
}

data "azurerm_storage_container" "iot_data" {
  name               = var.iot_data_storage_account_container_name
  storage_account_id = data.azurerm_storage_account.iot.id
}

resource "azurerm_role_assignment" "iot_data" {
  principal_id         = module.aks_workload_identity.managed_identity_principal_id
  scope                = data.azurerm_storage_container.iot_data.id
  role_definition_name = "Storage Blob Data Reader"
}

module "naming_azurerm_storage_account_iothub_data" {
  source  = "registry.terraform.io/azure/naming/azurerm"
  version = "0.4.3"
  suffix = [
    "flowanalyzer",
    var.environment,
    var.location_suffix,
  ]
}

data "azurerm_subnet" "private_endpoints" {
  resource_group_name  = data.terraform_remote_state.base_infra.outputs.base_infra.vnet_rg
  virtual_network_name = data.terraform_remote_state.base_infra.outputs.base_infra.vnet_name
  name                 = data.terraform_remote_state.base_infra.outputs.base_infra.vnet_private_endpoint_subnet_name
}

module "data_storage_account" {
  source           = "registry.terraform.io/Azure/avm-res-storage-storageaccount/azurerm"
  version          = "0.6.8"
  enable_telemetry = false

  name                = module.naming_azurerm_storage_account_iothub_data.storage_account.name
  resource_group_name = data.azurerm_resource_group.rg.name
  location            = data.azurerm_resource_group.rg.location

  shared_access_key_enabled     = true
  public_network_access_enabled = true
  network_rules                 = null

  containers = {
    reference = {
      name = "reference"
    }
    results = {
      name = "results"
    }
    models = {
      name = "models"
    }
    datasets = {
      name = "datasets"
    }
  }

  private_endpoints = {
    primary = {
      private_dns_zone_resource_ids = [
        data.terraform_remote_state.base_infra.outputs.base_infra.private_dns_zone_resource_ids.azure_storage_blob
      ]
      subnet_resource_id = data.azurerm_subnet.private_endpoints.id
      subresource_name   = "blob"
    }
  }

  tags = local.base_tags
}

resource "azurerm_role_assignment" "result_data" {
  principal_id         = module.aks_workload_identity.managed_identity_principal_id
  scope                = module.data_storage_account.resource_id
  role_definition_name = "Storage Blob Data Contributor"
}

data "azurerm_user_assigned_identity" "mlflow_identity" {
  resource_group_name = "rg-mlflow-dev-northeu"
  name                = "umi-mlflow"
}

resource "azurerm_role_assignment" "mlflow_identity_models" {
  principal_id         = data.azurerm_user_assigned_identity.mlflow_identity.principal_id
  scope                = module.data_storage_account.containers["models"].id
  role_definition_name = "Storage Blob Data Contributor"
}
