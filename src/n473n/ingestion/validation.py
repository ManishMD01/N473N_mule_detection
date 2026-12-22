"""Dataset validation for synthetic and ingested records."""

from __future__ import annotations

from ..ingestion.schemas import Dataset


class DatasetValidationError(ValueError):
    """Raised when an ingested dataset violates integrity constraints."""


def validate_dataset(dataset: Dataset) -> None:
    account_ids = [account.account_id for account in dataset.accounts]
    if len(account_ids) != len(set(account_ids)):
        raise DatasetValidationError("duplicate account_id values")
    account_set = set(account_ids)
    if len(dataset.labels) != len(account_ids):
        raise DatasetValidationError("label count does not match account count")
    missing_labels = account_set - {label.account_id for label in dataset.labels}
    if missing_labels:
        raise DatasetValidationError(
            f"missing labels for accounts: {sorted(missing_labels)[:5]}"
        )
    unknown_labels = {label.account_id for label in dataset.labels} - account_set
    if unknown_labels:
        raise DatasetValidationError("labels reference unknown accounts")
    device_ids = {device.device_id for device in dataset.devices}
    ip_ids = {ip.ip_id for ip in dataset.ips}
    for account in dataset.accounts:
        unknown_devices = set(account.device_ids) - device_ids
        unknown_ips = set(account.ip_ids) - ip_ids
        if unknown_devices or unknown_ips:
            raise DatasetValidationError(
                f"account {account.account_id} references unknown devices/IPs"
            )
    for txn in dataset.transactions:
        if txn.from_account_id not in account_set or txn.to_account_id not in account_set:
            raise DatasetValidationError(
                f"transaction {txn.transaction_id} references unknown accounts"
            )
        if txn.from_account_id == txn.to_account_id:
            raise DatasetValidationError(
                f"transaction {txn.transaction_id} has a self-loop"
            )
