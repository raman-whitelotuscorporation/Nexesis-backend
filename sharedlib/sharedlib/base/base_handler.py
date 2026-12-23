"""
sharedlib/base/base_handler.py
Mirrors mrkutil BaseHandler exactly:
  - Subclasses register via name() → sub_classes dict
  - process_data() dispatches by method name
  - process() is the single entry point per handler
"""
import abc
import logging
from sharedlib.db.tenant import tenant_scope
from sharedlib.responses import ServiceResponse

logger = logging.getLogger(__name__)


class BaseHandler(metaclass=abc.ABCMeta):
    sub_classes: dict = {}

    @classmethod
    def initialize(cls):
        for sub_cls in cls.__subclasses__():
            if sub_cls.name():
                cls.sub_classes[sub_cls.name()] = sub_cls

    @staticmethod
    @abc.abstractmethod
    def name() -> str:
        raise NotImplementedError

    @abc.abstractmethod
    def process(self, data: dict, corr_id: str):
        raise NotImplementedError

    @classmethod
    def process_data(cls, data: dict, corr_id: str):
        if not cls.sub_classes:
            cls.initialize()

        logger.info("process_data method: %s", data.get("method"))
        handler = cls.sub_classes.get(data.get("method", ""), None)
        if handler:
            logger.info("process_data found handler: %s", handler)
            request = data.get("request")
            tenant_id = request.get("tenant_id") if isinstance(request, dict) else None
            with tenant_scope(tenant_id):
                return handler().process(data, corr_id)
        logger.warning("No handler for method: %s", data.get("method"))
        return ServiceResponse(404, "Method not found.")
