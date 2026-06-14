from sqlalchemy import Column
from sqlalchemy import Integer
from sqlalchemy import String
from database.db import Base


class RecipeHistory(Base):
    __tablename__ = "recipe_history"

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )
    ingredients = Column(
        String,
        nullable=False
    )

    recipe = Column(
        String,
        nullable=False
    )

    created_at = Column(
        String,
        nullable=False
    )