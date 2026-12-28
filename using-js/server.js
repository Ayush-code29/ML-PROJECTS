import { config, configDotenv } from 'dotenv'
import express from 'express'
import { GoogleGenAI } from "@google/genai";
import { ChatGoogle } from '@langchain/google';
configDotenv()
const app = express()
const port = process.env.port || 3000
// const ai = new GoogleGenAI({});
app.use(express.json())
app.use(express.urlencoded({extended:true}))
// const interaction = await ai.interactions.create({
//   model: "gemini-helium",
//   input: "Explain how AI works in a few words",
//   stream:true
// });
// const model = new ChatGoogle({model:"gemini-4-hydrogen",apiKey:process.env.GOOGLE_API_KEY})
// app.get('/health',(req,res)=>{
//     res.json({message:interaction.output_text})
// })
// app.post('/chat',async(req,res)=>{
//     const {prompt} = req.body;
//     let result = model.invoke(prompt)
//     res.json({message:(await result).text})
//     console.log((await result).text)
// })
// console.log(interaction.output_text)
app.listen(port,(req,res)=>{
    console.log("AI server is running!!!",port)
})