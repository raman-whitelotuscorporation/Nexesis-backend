"""
sharedlib/communication/trigger_service.py
Mirrors mrkutil atrigger_service() / trigger_service() exactly.
Fire-and-forget: publishes to destination exchange, does NOT wait for reply.
"""
from __future__ import annotations
import asyncio
import json
import logging
import os
import uuid

import aio_pika

logger = logging.getLogger(__name__)

_RABBIT_URL = lambda: os.getenv("RABBIT_URL", "amqp://guest:guest@rabbitmq:5672/")


async def atrigger_service(
    request_data: dict,
    destination: str,
    source: str,
    corr_id: str = "none",
) -> None:
    """
    Async fire-and-forget — mirrors mrkutil atrigger_service() exactly.
    Schedules as background task; caller is never blocked.
    """
    if not corr_id or corr_id == "none":
        corr_id = str(uuid.uuid4())
    asyncio.create_task(_publish(request_data, destination, source, corr_id))


async def _publish(
    request_data: dict,
    destination: str,
    source: str,
    corr_id: str,
) -> None:
    try:
        connection = await aio_pika.connect_robust(_RABBIT_URL())
        async with connection:
            channel = await connection.channel()
            exchange = await channel.declare_exchange(
                destination, aio_pika.ExchangeType.DIRECT, durable=True
            )
            payload = {
                "data": request_data,
                "meta": {"source": source, "correlationId": corr_id},
            }
            dest_routing_key = destination.replace("_exchange", "_queue")
            await exchange.publish(
                aio_pika.Message(
                    body=json.dumps(payload).encode(),
                    correlation_id=corr_id,
                    content_type="application/json",
                    headers={"x-wl-message-type": "request"},
                ),
                routing_key=dest_routing_key,
            )
            logger.info(
                "atrigger_service method=%s → %s",
                request_data.get("method"), destination,
            )
    except Exception as e:
        logger.warning(
            "atrigger_service failed method=%s dest=%s: %s",
            request_data.get("method"), destination, e,
        )


def trigger_service(
    request_data: dict,
    destination: str,
    source: str,
    corr_id: str = "none",
) -> None:
    """Sync fire-and-forget — mirrors mrkutil trigger_service()."""
    if not corr_id or corr_id == "none":
        corr_id = str(uuid.uuid4())
    asyncio.run(_publish(request_data, destination, source, corr_id))


async def apublish_service(
    request_data: dict,
    destination: str,
    source: str,
    corr_id: str | None = None,
    meta_extra: dict | None = None,
) -> str:
    """Publish a durable job and wait for the broker's publisher confirmation.

    Unlike ``atrigger_service``, this function does not schedule background work
    and return before publishing. It is intended for requests that must not
    report acceptance until RabbitMQ has confirmed the message.
    """
    if not corr_id or corr_id == "none":
        corr_id = str(uuid.uuid4())
    connection = await aio_pika.connect_robust(_RABBIT_URL())
    async with connection:
        channel = await connection.channel(publisher_confirms=True, on_return_raises=True)
        exchange = await channel.declare_exchange(
            destination, aio_pika.ExchangeType.DIRECT, durable=True
        )
        payload = {
            "data": request_data,
            "meta": {"source": source, "correlationId": corr_id, **(meta_extra or {})},
        }
        routing_key = destination.replace("_exchange", "_queue")
        await exchange.publish(
            aio_pika.Message(
                body=json.dumps(payload).encode(),
                correlation_id=corr_id,
                content_type="application/json",
                delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
                headers={"x-wl-message-type": "request"},
            ),
            routing_key=routing_key,
            mandatory=True,
        )
    logger.info("apublish_service confirmed method=%s dest=%s corr_id=%s", request_data.get("method"), destination, corr_id)
    return corr_id
