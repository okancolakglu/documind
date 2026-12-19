"""DTOs for collections."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

TsConfig = Literal["simple", "turkish", "english"]


class CollectionCreate(BaseModel):
    name: str = Field(min_length=1, max_length=200)
    ts_config: TsConfig = "simple"


class CollectionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    ts_config: str
    corpus_version: int
    created_at: datetime


class CollectionPage(BaseModel):
    items: list[CollectionOut]
    next_cursor: str | None
