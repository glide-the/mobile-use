import json
from pathlib import Path

from jinja2 import Template
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from minitap.mobile_use.config import OutputConfig
from minitap.mobile_use.context import MobileUseContext
from minitap.mobile_use.graph.state import State
from minitap.mobile_use.services.llm import get_llm
from minitap.mobile_use.utils.conversations import is_ai_message
from minitap.mobile_use.utils.logger import get_logger
from minitap.mobile_use.utils.try_parse_json_object import try_parse_json_object, GLM_JSON_RESPONSE_PREFIX, GLM_JSON_RESPONSE_SUFFIX, PATTERN
from pydantic import BaseModel

logger = get_logger(__name__)


async def outputter(
    ctx: MobileUseContext, output_config: OutputConfig, graph_output: State
) -> dict:
    logger.info("Starting Outputter Agent")
    last_message = graph_output.messages[-1] if graph_output.messages else None

    system_message = (
        "You are a helpful assistant tasked with generating "
        + "the final structured output of a multi-agent reasoning process."
    )
    human_message = Template(
        Path(__file__).parent.joinpath("human.md").read_text(encoding="utf-8")
    ).render(
        initial_goal=graph_output.initial_goal,
        agents_thoughts=graph_output.agents_thoughts,
        structured_output=output_config.structured_output,
        output_description=output_config.output_description,
        last_ai_message=last_message.content
        if last_message and is_ai_message(message=last_message)
        else None,
    )

    messages: list[BaseMessage] = [
        SystemMessage(content=system_message),
        HumanMessage(content=human_message),
    ]

    if output_config.output_description:
        messages.append(HumanMessage(content=output_config.output_description))

    llm = get_llm(ctx=ctx, name="outputter", is_utils=True, temperature=1)

    if output_config.structured_output:
        schema: dict | type[BaseModel] | None = None
        so = output_config.structured_output

        if isinstance(so, dict):
            schema = so
        elif isinstance(so, BaseModel):
            schema = type(so)
        elif isinstance(so, type) and issubclass(so, BaseModel):
            schema = so

        if schema is not None:
            output_parser1 = PydanticOutputParser(pydantic_object=schema)
            
            prompts = ChatPromptTemplate.from_messages([
                ("system", f"{GLM_JSON_RESPONSE_PREFIX}\r\n{system_message}"),
                ("user", f"{human_message}{GLM_JSON_RESPONSE_SUFFIX}")
            ])
            
            if output_config.output_description:
                prompts = prompts + ChatPromptTemplate.from_messages([
                    ("user", output_config.output_description)
                ])
            
            messages = prompts.format_messages(format_json=output_parser1.get_format_instructions())
            
            response = await llm.ainvoke(messages)  # type: ignore
            
            logger.info(f"Outputter agent output parser format: {output_parser1.get_format_instructions()}")
            logger.info(f"Outputter agent response: {response.content}")

            action_match = PATTERN.search(str(response.content))
            if action_match is None:
                raise ValueError(f"Invalid extraction from contract: action_match json CONTRACT_EXTRACT_PROMPT")
                
            json_text, json_object = try_parse_json_object(action_match.group(1).strip())
            result = output_parser1.parse(json_text)
            
            if isinstance(result, BaseModel):
                return result.model_dump()
            return result
        else:
            response = await llm.ainvoke(messages)  # type: ignore
            if hasattr(response, "content"):
                return json.loads(response.content)  # type: ignore
            else:
                logger.info("Found unknown response type: " + str(type(response)))
            return response
    else:
        response = await llm.ainvoke(messages)  # type: ignore
        if hasattr(response, "content"):
            return json.loads(response.content)  # type: ignore
        else:
            logger.info("Found unknown response type: " + str(type(response)))
        return response
