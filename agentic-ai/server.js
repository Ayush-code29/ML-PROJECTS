
import express from 'express'
import dotenv from 'dotenv'
import { GoogleGenAI } from '@google/genai'

dotenv.config()

const app = express()
const port = process.env.PORT || 3000
const model = GoogleGenAI(model='gemini-3.5-flash-lite')

const ai = new GoogleGenAI({
    apiKey: process.env.GEMINI_API_KEY
})
app.listen(port, () => {
    console.log("Server is running on port", port)
})
