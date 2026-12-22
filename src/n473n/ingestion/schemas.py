"""Pydantic schemas and the in-memory synthetic dataset container."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

Typology = Literal[
    "layering",
    "smurfing",
    "dormant_spike",
    "shared_infrastructure",
    "legitimate",
]
Complicity = Literal["complicit", "unwitting", "deceived", "unknown"]
IncomeBand = Literal["lt_25k", "25_50k", "50_100k", "gt_100k"]
AccountType = Literal["checking", "savings", "business", "joint"]
AccountStatus = Literal["active", "dormant", "closed"]
Channel = Literal["atm", "online", "mobile", "wire", "pos", "internal"]
TxnStatus = Literal["completed", "pending", "reversed"]
DeviceType = Literal["mobile", "desktop", "tablet", "web"]
OperatingSystem = Literal["android", "ios", "windows", "macos", "linux"]


class KYCProfile(BaseModel):
    model_config = ConfigDict(frozen=True)

    full_name: str = Field(min_length=1, max_length=120)
    date_of_birth: date
    nationality: str = Field(min_length=2, max_length=80)
    country_of_residence: str = Field(min_length=2, max_length=80)
    occupation: str = Field(min_length=1, max_length=120)
    income_band: IncomeBand
    risk_tier: Literal["low", "medium", "high"]
    verified: bool
    id_verified_at: datetime | None = None


class Account(BaseModel):
    model_config = ConfigDict(frozen=False)

    account_id: str = Field(pattern=r"^ACC\d{5,}$")
    holder_id: str = Field(pattern=r"^HOL\d{5,}$")
    account_type: AccountType
    opened_at: datetime
    status: AccountStatus
    country: str
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    kyc: KYCProfile
    device_ids: list[str] = Field(default_factory=list)
    ip_ids: list[str] = Field(default_factory=list)
    opening_balance: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def validate_opening_balance(self) -> Self:
        if self.opening_balance != self.opening_balance or self.opening_balance in (
            float("inf"),
            float("-inf"),
        ):
            raise ValueError("opening_balance must be finite")
        return self


class Device(BaseModel):
    model_config = ConfigDict(frozen=True)

    device_id: str = Field(pattern=r"^DEV\d{5,}$")
    fingerprint: str = Field(min_length=8)
    device_type: DeviceType
    operating_system: OperatingSystem
    first_seen: datetime
    account_ids: list[str] = Field(default_factory=list)


class IPAddress(BaseModel):
    model_config = ConfigDict(frozen=True)

    ip_id: str = Field(pattern=r"^IP\d{5,}$")
    address: str = Field(min_length=7, max_length=45)
    country: str
    asn: str
    first_seen: datetime
    account_ids: list[str] = Field(default_factory=list)


class Transaction(BaseModel):
    model_config = ConfigDict(frozen=True)

    transaction_id: str = Field(pattern=r"^TXN\d{7,}$")
    from_account_id: str
    to_account_id: str
    amount: float = Field(gt=0, allow_inf_nan=False)
    currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")
    timestamp: datetime
    channel: Channel
    status: TxnStatus = "completed"
    memo: str | None = None

    @model_validator(mode="after")
    def validate_distinct_accounts(self) -> Self:
        if self.from_account_id == self.to_account_id:
            raise ValueError("transaction accounts must differ")
        if self.amount != self.amount or self.amount in (float("inf"), float("-inf")):
            raise ValueError("amount must be finite")
        return self


class AccountLabel(BaseModel):
    model_config = ConfigDict(frozen=True)

    account_id: str
    is_mule: bool
    typology: Typology
    complicity: Complicity
    confidence: float = Field(ge=0.0, le=1.0)
    notes: str = ""


@dataclass(frozen=True)
class Dataset:
    accounts: list[Account]
    devices: list[Device]
    ips: list[IPAddress]
    transactions: list[Transaction]
    labels: list[AccountLabel]
    observation_start: datetime
    observation_end: datetime

    def account_map(self) -> dict[str, Account]:
        return {account.account_id: account for account in self.accounts}

    def label_map(self) -> dict[str, AccountLabel]:
        return {label.account_id: label for label in self.labels}

    def to_dict(self) -> dict:
        return {
            "observation_start": self.observation_start.isoformat(),
            "observation_end": self.observation_end.isoformat(),
            "accounts": [account.model_dump(mode="json") for account in self.accounts],
            "devices": [device.model_dump(mode="json") for device in self.devices],
            "ips": [ip.model_dump(mode="json") for ip in self.ips],
            "transactions": [txn.model_dump(mode="json") for txn in self.transactions],
            "labels": [label.model_dump(mode="json") for label in self.labels],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> Self:
        return cls(
            accounts=[Account.model_validate(item) for item in payload["accounts"]],
            devices=[Device.model_validate(item) for item in payload["devices"]],
            ips=[IPAddress.model_validate(item) for item in payload["ips"]],
            transactions=[
                Transaction.model_validate(item) for item in payload["transactions"]
            ],
            labels=[AccountLabel.model_validate(item) for item in payload["labels"]],
            observation_start=datetime.fromisoformat(payload["observation_start"]),
            observation_end=datetime.fromisoformat(payload["observation_end"]),
        )

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> Self:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def mule_count(self) -> int:
        return sum(1 for label in self.labels if label.is_mule)
