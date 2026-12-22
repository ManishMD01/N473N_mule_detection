"""Synthetic bank-account dataset generator with embedded money-mule typologies."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Literal, cast

import numpy as np

from ..config import Settings
from .schemas import (
    Account,
    AccountLabel,
    Complicity,
    Dataset,
    Device,
    DeviceType,
    IPAddress,
    KYCProfile,
    OperatingSystem,
    Transaction,
    Typology,
)

OBSERVATION_END = datetime(2026, 12, 22, 23, 59, 59, tzinfo=UTC)

MULE_TYPHOLOGIES: tuple[Typology, ...] = (
    "layering",
    "smurfing",
    "dormant_spike",
    "shared_infrastructure",
)

FIRST_NAMES = [
    "Ava",
    "Liam",
    "Sofia",
    "Noah",
    "Mia",
    "Ethan",
    "Isabella",
    "Lucas",
    "Mali",
    "Zara",
    "Omar",
    "Nadia",
    "Kenji",
    "Priya",
    "Carlos",
    "Emma",
    "Ravi",
    "Sophie",
    "Andrei",
    "Fatima",
    "Diego",
    "Chloe",
    "Tariq",
    "Ingrid",
]
LAST_NAMES = [
    "Chen",
    "Silva",
    "Novak",
    "Okafor",
    "Patel",
    "Keller",
    "Haddad",
    "Rossi",
    "Kim",
    "Nguyen",
    "Fischer",
    "Ivanov",
    "Garcia",
    "Cohen",
    "Mbeki",
    "Larsen",
]
OCCUPATIONS = [
    "software engineer",
    "registered nurse",
    "teacher",
    "logistics coordinator",
    "small business owner",
    "accountant",
    "construction worker",
    "data analyst",
    "retail manager",
    "consultant",
    "driver",
    "student",
]
COUNTRIES = [
    "US",
    "GB",
    "DE",
    "NG",
    "PK",
    "RU",
    "CN",
    "BR",
    "IN",
    "MX",
    "FR",
    "NL",
    "TR",
    "VN",
    "AE",
]
INCOME_BANDS = ("lt_25k", "25_50k", "50_100k", "gt_100k")
COMPLICITY_WEIGHTS: dict[Typology, dict[Complicity, float]] = {
    "layering": {"complicit": 0.55, "unwitting": 0.25, "deceived": 0.20, "unknown": 0.0},
    "smurfing": {"complicit": 0.75, "unwitting": 0.15, "deceived": 0.10, "unknown": 0.0},
    "dormant_spike": {"complicit": 0.25, "unwitting": 0.50, "deceived": 0.25, "unknown": 0.0},
    "shared_infrastructure": {
        "complicit": 0.45,
        "unwitting": 0.30,
        "deceived": 0.25,
        "unknown": 0.0,
    },
}


class SyntheticGenerator:
    """Generate a reproducible synthetic banking graph with known mule labels."""

    def __init__(self, settings: Settings, seed: int | None = None) -> None:
        self.settings = settings
        self.gs = settings.generator
        self.seed = settings.seed if seed is None else seed
        self.rng = np.random.default_rng(self.seed)
        self._start = OBSERVATION_END - timedelta(days=self.gs.observation_days)
        self._end = OBSERVATION_END
        self._accounts: dict[str, Account] = {}
        self._devices: dict[str, Device] = {}
        self._ips: dict[str, IPAddress] = {}
        self._transactions: list[Transaction] = []
        self._labels: dict[str, AccountLabel] = {}
        self._ring_members: set[str] = set()

    def generate(
        self,
        num_accounts: int | None = None,
        observation_days: int | None = None,
        mule_ratio: float | None = None,
    ) -> Dataset:
        n_accounts = num_accounts or self.gs.num_accounts
        if n_accounts < 10:
            raise ValueError("num_accounts must be at least 10 for a meaningful graph")
        days = observation_days or self.gs.observation_days
        if days < 14:
            raise ValueError("observation_days must be at least 14")
        ratio = self.gs.mule_ratio if mule_ratio is None else mule_ratio
        if not 0 <= ratio < 1:
            raise ValueError("mule_ratio must be in [0, 1)")

        self._start = OBSERVATION_END - timedelta(days=days)
        self._end = OBSERVATION_END
        self._accounts.clear()
        self._devices.clear()
        self._ips.clear()
        self._transactions.clear()
        self._labels.clear()
        self._ring_members.clear()
        self.rng = np.random.default_rng(self.seed)

        mule_count = int(round(n_accounts * ratio))
        mule_count = max(1, min(mule_count, n_accounts - 1)) if ratio > 0 else 0
        counts = self._allocate_counts(mule_count, self.gs.typology_weights)
        typologies: list[Typology] = [
            typology for typology, count in counts.items() for _ in range(count)
        ]
        typologies.extend(["legitimate"] * (n_accounts - len(typologies)))
        self.rng.shuffle(typologies)

        for index, typology in enumerate(typologies, start=1):
            self._create_account(index, typology)

        self._assign_devices_and_ips()
        rings = self._build_rings()
        self._add_shared_infrastructure(rings)

        for typology in MULE_TYPHOLOGIES:
            for ring in rings.get(typology, []):
                if typology == "layering":
                    self._generate_layering_ring(ring)
                elif typology == "smurfing":
                    self._generate_smurfing_ring(ring)
                else:
                    self._generate_shared_infrastructure_ring(ring)

        for account_id, label in self._labels.items():
            if not label.is_mule:
                self._generate_legitimate_activity(account_id)

        for account_id, label in self._labels.items():
            if label.is_mule and not any(
                txn.from_account_id == account_id or txn.to_account_id == account_id
                for txn in self._transactions
            ):
                fallback = self._random_account(exclude={account_id})
                self._add_transaction(
                    fallback,
                    account_id,
                    amount=float(self.rng.uniform(500, 5000)),
                    timestamp=self._random_ts(),
                )

        for account_id in list(self._accounts):
            if account_id not in self._labels:
                typology = self._account_typology(account_id)
                self._labels[account_id] = self._make_label(account_id, typology, is_mule=False)

        transactions = sorted(
            self._transactions, key=lambda txn: (txn.timestamp, txn.transaction_id)
        )
        return Dataset(
            accounts=list(self._accounts.values()),
            devices=list(self._devices.values()),
            ips=list(self._ips.values()),
            transactions=transactions,
            labels=[self._labels[account.account_id] for account in self._accounts.values()],
            observation_start=self._start,
            observation_end=self._end,
        )

    # ------------------------------------------------------------------ setup
    def _allocate_counts(self, total: int, weights: Mapping[str, float]) -> dict[Typology, int]:
        keys: list[Typology] = [cast(Typology, key) for key, value in weights.items() if value > 0]
        if not keys:
            keys = ["layering"]
        normalized = sum(weights[key] for key in keys)
        raw = {key: total * weights[key] / normalized for key in keys}
        counts = {key: int(math.floor(raw[key])) for key in keys}
        remainder = total - sum(counts.values())
        order = sorted(keys, key=lambda key: raw[key] - counts[key], reverse=True)
        for offset in range(max(0, remainder)):
            counts[order[offset % len(order)]] += 1
        if total >= len(keys):
            for key in keys:
                if counts[key] == 0:
                    donor = max(keys, key=lambda candidate: counts[candidate])
                    counts[donor] -= 1
                    counts[key] += 1
        return counts

    def _create_account(self, index: int, typology: Typology) -> None:
        account_id = f"ACC{index:05d}"
        holder_id = f"HOL{index:05d}"
        is_mule = typology != "legitimate"
        account_type = (
            str(self.rng.choice(["business", "joint", "checking", "checking", "savings"]))
            if is_mule
            else str(self.rng.choice(["checking", "checking", "savings", "business", "joint"]))
        )
        if typology == "dormant_spike":
            opened_days = float(self.rng.uniform(700, 1500))
        elif is_mule:
            opened_days = float(self.rng.uniform(30, 1100))
        elif self.rng.random() < 0.06:
            opened_days = float(self.rng.uniform(1, 60))
        else:
            opened_days = float(self.rng.uniform(60, 1800))

        opened_at = self._start - timedelta(days=opened_days)
        if opened_at >= self._end:
            opened_at = self._end - timedelta(days=1)

        if is_mule:
            risk_tier = str(
                self.rng.choice(["high", "high", "medium", "low"], p=[0.65, 0.2, 0.1, 0.05])
            )
            verified = bool(self.rng.random() < 0.9)
            opening_balance = float(self.rng.uniform(0, 2500))
            status = "active"
        else:
            risk_tier = str(
                self.rng.choice(
                    ["low", "low", "medium", "medium", "high"], p=[0.6, 0.2, 0.15, 0.04, 0.01]
                )
            )
            verified = bool(self.rng.random() < 0.96)
            opening_balance = float(self.rng.lognormal(mean=math.log(2500), sigma=0.9))
            if self.rng.random() < 0.08:
                status = "dormant"
            else:
                status = "active"
            if self.rng.random() < 0.02:
                status = "closed"

        country = str(self.rng.choice(COUNTRIES))
        income_band = str(
            self.rng.choice(INCOME_BANDS, p=[0.35, 0.3, 0.25, 0.1])
            if not is_mule
            else self.rng.choice(["lt_25k", "25_50k", "50_100k"], p=[0.4, 0.4, 0.2])
        )
        age_years = int(self.rng.integers(18, 81))
        year = opened_at.year - age_years
        dob = datetime(year, int(self.rng.integers(1, 13)), int(self.rng.integers(1, 29))).date()
        if dob >= opened_at.date():
            dob = opened_at.date() - timedelta(days=int(self.rng.integers(30, 365 * 18)))

        kyc = KYCProfile(
            full_name=f"{self.rng.choice(FIRST_NAMES)} {self.rng.choice(LAST_NAMES)}",
            date_of_birth=dob,
            nationality=country,
            country_of_residence=country,
            occupation=str(self.rng.choice(OCCUPATIONS)),
            income_band=income_band,  # type: ignore[arg-type]
            risk_tier=risk_tier,  # type: ignore[arg-type]
            verified=verified,
            id_verified_at=opened_at + timedelta(days=float(self.rng.integers(0, 7))),
        )
        account = Account(
            account_id=account_id,
            holder_id=holder_id,
            account_type=account_type,  # type: ignore[arg-type]
            opened_at=opened_at,
            status=status,  # type: ignore[arg-type]
            country=country,
            kyc=kyc,
            opening_balance=round(opening_balance, 2),
        )
        self._accounts[account_id] = account
        self._labels[account_id] = self._make_label(account_id, typology, is_mule=is_mule)

    def _assign_devices_and_ips(self) -> None:
        for account_id in self._accounts:
            account = self._accounts[account_id]
            device_count = 1 if self.rng.random() < 0.75 else 2
            for _ in range(device_count):
                device = self._add_device([account_id])
                account.device_ids.append(device.device_id)
            ip_count = 1 if self.rng.random() < 0.8 else 2
            for _ in range(ip_count):
                ip = self._add_ip([account_id])
                account.ip_ids.append(ip.ip_id)

    def _build_rings(self) -> dict[Typology, list[list[str]]]:
        rings: dict[Typology, list[list[str]]] = {
            "layering": [],
            "smurfing": [],
            "shared_infrastructure": [],
        }
        pools: dict[Typology, list[str]] = {
            typology: [
                account.account_id
                for account in self._accounts.values()
                if self._labels[account.account_id].typology == typology
            ]
            for typology in rings
        }
        for typology, pool in pools.items():
            self.rng.shuffle(pool)
            min_size = max(2, min(self.gs.min_ring_size, len(pool)))
            max_size = min(self.gs.max_ring_size, len(pool))
            while pool:
                size = (
                    int(self.rng.integers(min_size, max_size + 1))
                    if max_size > min_size
                    else min_size
                )
                size = min(size, len(pool))
                ring = pool[:size]
                del pool[:size]
                self._ring_members.update(ring)
                rings[typology].append(ring)
        return rings

    def _add_shared_infrastructure(self, rings: dict[Typology, list[list[str]]]) -> None:
        legit_ids = [
            account.account_id
            for account in self._accounts.values()
            if self._labels[account.account_id].typology == "legitimate"
            and account.account_id not in self._ring_members
        ]
        for ring_list in rings.values():
            for ring in ring_list:
                shared_device = self._add_device(ring)
                shared_ip = self._add_ip(ring)
                for account_id in ring:
                    account = self._accounts[account_id]
                    account.device_ids.append(shared_device.device_id)
                    account.ip_ids.append(shared_ip.ip_id)
                if self.rng.random() < 0.35 and legit_ids:
                    outside = str(self.rng.choice(legit_ids))
                    extra_members = [outside, *ring]
                    extra_device = self._add_device(extra_members)
                    extra_ip = self._add_ip(extra_members)
                    for account_id in extra_members:
                        self._accounts[account_id].device_ids.append(extra_device.device_id)
                        self._accounts[account_id].ip_ids.append(extra_ip.ip_id)

    # ------------------------------------------------------------- transactions
    def _generate_layering_ring(self, ring: list[str]) -> None:
        hub = ring[0]
        others = ring[1:]
        for _ in range(int(self.rng.integers(2, 6))):
            source = self._random_account(exclude={hub})
            timestamp = self._random_ts()
            amount = self._lognormal(18_000, 1.1, low=2_000, high=250_000)
            channel = "wire" if amount > 50_000 else "online"
            self._add_transaction(source, hub, amount, timestamp, channel=channel)
            for _ in range(int(self.rng.integers(1, 4))):
                destination = self._random_choice(others + [self._random_account(exclude={hub})])
                delay = timedelta(minutes=float(self.rng.uniform(5, 1_440)))
                out_amount = amount * float(self.rng.uniform(0.35, 0.98))
                self._add_transaction(
                    hub,
                    destination,
                    out_amount,
                    timestamp + delay,
                    channel="wire" if out_amount > 20_000 else "online",
                )
        for account_id in others:
            if not self._has_inbound(account_id):
                source = self._random_account(exclude={account_id})
                self._add_transaction(
                    source,
                    account_id,
                    self._lognormal(12_000, 1.0, low=1_000, high=120_000),
                    self._random_ts(),
                    channel="online",
                )
            if not self._has_outbound(account_id):
                destination = self._random_account(exclude={account_id})
                self._add_transaction(
                    account_id,
                    destination,
                    self._lognormal(9_000, 1.0, low=1_000, high=100_000),
                    self._random_ts(),
                    channel="mobile",
                )
            if self.rng.random() < 0.6:
                peers = [member for member in others if member != account_id]
                choices = peers + [self._random_account(exclude={account_id})]
                destination = self._random_choice(choices)
                self._add_transaction(
                    account_id,
                    destination,
                    self._lognormal(6_000, 1.0, low=500, high=80_000),
                    self._random_ts() + timedelta(hours=float(self.rng.uniform(0, 24))),
                    channel="online",
                )

    def _generate_smurfing_ring(self, ring: list[str]) -> None:
        hub = ring[0]
        smurfs = ring[1:]
        threshold = self.gs.structuring_threshold
        for smurf in smurfs:
            for _ in range(int(self.rng.integers(3, 9))):
                amount = float(self.rng.uniform(0.60 * threshold, 0.98 * threshold))
                channel = str(self.rng.choice(["online", "mobile", "atm", "internal"]))
                self._add_transaction(smurf, hub, amount, self._random_ts(), channel=channel)
        for _ in range(int(self.rng.integers(2, 6))):
            destination = self._random_account(exclude={hub})
            amount = self._lognormal(45_000, 1.1, low=10_000, high=500_000)
            self._add_transaction(hub, destination, amount, self._random_ts(), channel="wire")
        for smurf in smurfs:
            if self.rng.random() < 0.5:
                self._add_transaction(
                    self._random_account(exclude={smurf}),
                    smurf,
                    self._lognormal(3_000, 0.9, low=200, high=20_000),
                    self._random_ts(),
                    channel="online",
                )
            if self.rng.random() < 0.4:
                self._add_transaction(
                    smurf,
                    self._random_account(exclude={smurf}),
                    self._lognormal(1_500, 0.9, low=100, high=15_000),
                    self._random_ts(),
                    channel="mobile",
                )

    def _generate_shared_infrastructure_ring(self, ring: list[str]) -> None:
        for account_id in ring:
            for _ in range(int(self.rng.integers(2, 7))):
                if self.rng.random() < 0.55:
                    source = self._random_account(exclude={account_id})
                    self._add_transaction(
                        source,
                        account_id,
                        self._lognormal(10_000, 1.1, low=1_000, high=150_000),
                        self._random_ts(),
                        channel=str(self.rng.choice(["online", "mobile", "wire"])),
                    )
                else:
                    destination = self._random_account(exclude={account_id})
                    self._add_transaction(
                        account_id,
                        destination,
                        self._lognormal(8_000, 1.1, low=1_000, high=120_000),
                        self._random_ts(),
                        channel=str(self.rng.choice(["online", "mobile", "wire"])),
                    )
        for account_id in ring:
            if not self._has_inbound(account_id) or not self._has_outbound(account_id):
                other = self._random_account(exclude={account_id})
                if not self._has_inbound(account_id):
                    self._add_transaction(
                        other,
                        account_id,
                        self._lognormal(9_000, 1.0, low=1_000, high=100_000),
                        self._random_ts(),
                    )
                if not self._has_outbound(account_id):
                    self._add_transaction(
                        account_id,
                        other,
                        self._lognormal(7_000, 1.0, low=1_000, high=90_000),
                        self._random_ts(),
                    )

    def _generate_legitimate_activity(self, account_id: str) -> None:
        account = self._accounts[account_id]
        if self.rng.random() < 0.07:
            count = int(self.rng.integers(0, 3))
            for _ in range(count):
                if self.rng.random() < 0.5:
                    self._add_transaction(
                        self._random_account(exclude={account_id}),
                        account_id,
                        self._lognormal(2_000, 1.0, low=100, high=20_000),
                        self._random_ts(after=account.opened_at),
                        channel="online",
                    )
                else:
                    self._add_transaction(
                        account_id,
                        self._random_account(exclude={account_id}),
                        self._lognormal(1_500, 1.0, low=50, high=15_000),
                        self._random_ts(after=account.opened_at),
                        channel="mobile",
                    )
            return

        txn_count = int(self.rng.integers(12, 61))
        employer = self._random_account(exclude={account_id})
        for _ in range(int(self.rng.integers(1, 3))):
            salary = self._lognormal(4_500, 0.7, low=800, high=15_000)
            timestamp = self._random_ts(after=account.opened_at)
            self._add_transaction(employer, account_id, salary, timestamp, channel="wire")
        for _ in range(txn_count):
            incoming = self.rng.random() < 0.55
            if incoming:
                counterparty = self._random_account(exclude={account_id})
                amount = self._lognormal(3_000, 1.2, low=50, high=40_000)
                channel = str(
                    self.rng.choice(["online", "mobile", "wire", "atm", "pos", "internal"])
                )
                self._add_transaction(
                    counterparty, account_id, amount, self._random_ts(), channel=channel
                )
            else:
                counterparty = self._random_account(exclude={account_id})
                amount = self._lognormal(1_800, 1.2, low=20, high=25_000)
                channel = str(self.rng.choice(["online", "mobile", "pos", "atm", "internal"]))
                self._add_transaction(
                    account_id, counterparty, amount, self._random_ts(), channel=channel
                )

    # ------------------------------------------------------------------- helpers
    def _make_label(self, account_id: str, typology: Typology, is_mule: bool) -> AccountLabel:
        if not is_mule:
            return AccountLabel(
                account_id=account_id,
                is_mule=False,
                typology="legitimate",
                complicity="unknown",
                confidence=0.99,
                notes="Synthetic account with routine personal or business activity.",
            )
        weights = COMPLICITY_WEIGHTS[typology]
        complicity = str(
            self.rng.choice(
                list(weights),
                p=[weights[value] for value in weights],
            )
        )
        confidence = float(self.rng.uniform(0.92, 0.99))
        notes = {
            "layering": "Rapid pass-through and layering across multiple accounts.",
            "smurfing": "Sub-threshold deposits consolidated by a mule hub.",
            "dormant_spike": "Sudden high-value activity after a prolonged dormancy period.",
            "shared_infrastructure": (
                "Activity linked through shared devices and network infrastructure."
            ),
        }[typology]
        return AccountLabel(
            account_id=account_id,
            is_mule=True,
            typology=typology,
            complicity=complicity,  # type: ignore[arg-type]
            confidence=round(confidence, 4),
            notes=notes,
        )

    def _add_device(self, account_ids: Iterable[str]) -> Device:
        ids = list(account_ids)
        device = Device(
            device_id=f"DEV{len(self._devices) + 1:05d}",
            fingerprint=f"fp-{self.rng.integers(0, 2**63):016x}",
            device_type=cast(DeviceType, self.rng.choice(["mobile", "desktop", "tablet", "web"])),
            operating_system=cast(
                OperatingSystem,
                self.rng.choice(["android", "ios", "windows", "macos", "linux"]),
            ),
            first_seen=self._start,
            account_ids=ids,
        )
        self._devices[device.device_id] = device
        for account_id in ids:
            self._accounts[account_id].device_ids.append(device.device_id)
        return device

    def _add_ip(self, account_ids: Iterable[str]) -> IPAddress:
        ids = list(account_ids)
        ip = IPAddress(
            ip_id=f"IP{len(self._ips) + 1:05d}",
            address=self._generate_ip(),
            country=str(self.rng.choice(COUNTRIES)),
            asn=f"AS{int(self.rng.integers(1000, 999999))}",
            first_seen=self._start,
            account_ids=ids,
        )
        self._ips[ip.ip_id] = ip
        for account_id in ids:
            self._accounts[account_id].ip_ids.append(ip.ip_id)
        return ip

    def _generate_ip(self) -> str:
        while True:
            first = int(self.rng.integers(1, 224))
            if first in {10, 127, 0}:
                continue
            second = int(self.rng.integers(1, 255))
            if first == 172 and 16 <= second <= 31:
                continue
            if first == 192 and second == 168:
                continue
            return ".".join(
                str(part)
                for part in (
                    first,
                    second,
                    int(self.rng.integers(1, 255)),
                    int(self.rng.integers(1, 255)),
                )
            )

    def _add_transaction(
        self,
        source: str,
        destination: str,
        amount: float,
        timestamp: datetime,
        channel: str = "online",
        memo: str | None = None,
        status: Literal["completed", "pending", "reversed"] = "completed",
    ) -> Transaction:
        if source not in self._accounts or destination not in self._accounts:
            raise ValueError("unknown account in transaction")
        opened_at = max(self._accounts[source].opened_at, self._accounts[destination].opened_at)
        if timestamp < opened_at:
            timestamp = opened_at + timedelta(seconds=float(self.rng.integers(1, 3600)))
        timestamp = min(max(timestamp, self._start), self._end)
        txn = Transaction(
            transaction_id=f"TXN{len(self._transactions) + 1:07d}",
            from_account_id=source,
            to_account_id=destination,
            amount=round(float(amount), 2),
            currency="USD",
            timestamp=timestamp,
            channel=channel,  # type: ignore[arg-type]
            status=status,
            memo=memo,
        )
        self._transactions.append(txn)
        return txn

    def _random_ts(self, after: datetime | None = None, before: datetime | None = None) -> datetime:
        low = max(self._start, after or self._start)
        high = min(self._end, before or self._end)
        if high <= low:
            return low
        return low + timedelta(seconds=float(self.rng.uniform(0, (high - low).total_seconds())))

    def _random_account(self, exclude: set[str] | None = None) -> str:
        blocked = exclude or set()
        candidates = [account_id for account_id in self._accounts if account_id not in blocked]
        if not candidates:
            raise ValueError("no account available")
        return str(self.rng.choice(candidates))

    def _random_choice(self, choices: list[str]) -> str:
        return str(self.rng.choice(choices))

    def _lognormal(
        self,
        median: float,
        sigma: float = 1.0,
        low: float | None = None,
        high: float | None = None,
    ) -> float:
        value = float(self.rng.lognormal(mean=math.log(max(median, 1.0)), sigma=sigma))
        if low is not None:
            value = max(value, low)
        if high is not None:
            value = min(value, high)
        return value

    def _has_inbound(self, account_id: str) -> bool:
        return any(txn.to_account_id == account_id for txn in self._transactions)

    def _has_outbound(self, account_id: str) -> bool:
        return any(txn.from_account_id == account_id for txn in self._transactions)

    def _account_typology(self, account_id: str) -> Typology:
        label = self._labels.get(account_id)
        return label.typology if label else "legitimate"


def generate_dataset(
    settings: Settings,
    seed: int | None = None,
    num_accounts: int | None = None,
    observation_days: int | None = None,
    mule_ratio: float | None = None,
) -> Dataset:
    """Convenience wrapper around :class:`SyntheticGenerator`."""
    return SyntheticGenerator(settings, seed=seed).generate(
        num_accounts=num_accounts,
        observation_days=observation_days,
        mule_ratio=mule_ratio,
    )
